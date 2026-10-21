#!/bin/bash
#SBATCH -J /leonardo_work/IscrC_ECOMA/Braga/tevatron/run_ev_rank_llama
#SBATCH -o /leonardo_work/IscrC_ECOMA/Braga/tevatron/run_ev_rank_llama.%J.txt
#SBATCH -e /leonardo_work/IscrC_ECOMA/Braga/tevatron/run_ev_rank_llama.%J.txt
#SBATCH --nodes=1                    
#SBATCH --ntasks-per-node=1      
#SBATCH --gres=gpu:1    
#SBATCH --time=09:10:00              
#SBATCH --account=IscrC_ECOMA      
#SBATCH --partition=boost_usr_prod 
#SBATCH --qos=normal #normal boost_qos_dbg
#SBATCH --mem=100GB
#SBATCH --mail-type=ALL

set -e

module load profile/deeplrn
module load cineca-ai


# -------------------------
# ENV
# -------------------------
export HF_HOME=/leonardo_scratch/large/userexternal/$USER/hf_home
export HF_DATASETS_CACHE=/leonardo_scratch/large/userexternal/$USER/hf_datasets_cache
export TRANSFORMERS_CACHE=/leonardo_scratch/large/userexternal/$USER/hf_models_cache
export TMPDIR=/leonardo_scratch/large/userexternal/$USER/tmp
mkdir -p $HF_HOME $HF_DATASETS_CACHE $TRANSFORMERS_CACHE $TMPDIR

# -------------------------
# PROJECT
# -------------------------
cd /leonardo_work/IscrC_ECOMA/Braga/tevatron
export PYTHONPATH=/leonardo_work/IscrC_ECOMA/Braga/tevatron/src:$PYTHONPATH

# for name in _relevant_bos
# do

# CUDA_VISIBLE_DEVICES=0 python /leonardo_work/IscrC_ECOMA/Braga/tevatron/src/tevatron/reranker/driver/rerank.py \
#   --output_dir=temp \
#   --model_name_or_path /leonardo_scratch/fast/IscrC_ECOMA/model_rankllama_repllama_negatives_aug${name} \
#   --tokenizer_name /leonardo_scratch/fast/IscrC_ECOMA/model_rankllama_repllama_negatives_aug${name} \
#   --dataset_path /leonardo_work/IscrC_ECOMA/Braga/tevatron/Results/rerank_input.repllama.psg.dl19.jsonl \
#   --per_device_eval_batch_size 64 \
#   --rerank_max_len 196 \
#   --relevant_prefix 'relevant:' \
#   --append_eos_token \
#   --dataset_name json \
#   --query_prefix "query:" \
#   --passage_prefix "document:" \
#   --rerank_output_path /leonardo_work/IscrC_ECOMA/Braga/tevatron/run.rankllama_negatives_light_${name}.psg.dl19.txt

#   CUDA_VISIBLE_DEVICES=0 python /leonardo_work/IscrC_ECOMA/Braga/tevatron/src/tevatron/reranker/driver/rerank.py \
#   --output_dir=temp \
#   --model_name_or_path /leonardo_scratch/fast/IscrC_ECOMA/model_rankllama_repllama_negatives_aug${name} \
#   --tokenizer_name /leonardo_scratch/fast/IscrC_ECOMA/model_rankllama_repllama_negatives_aug${name} \
#   --dataset_path /leonardo_work/IscrC_ECOMA/Braga/tevatron/Results/rerank_input.repllama.psg.dl20.jsonl \
#   --per_device_eval_batch_size 64 \
#   --rerank_max_len 196 \
#   --relevant_prefix 'relevant:' \
#   --append_eos_token \
#   --dataset_name json \
#   --query_prefix "query:" \
#   --passage_prefix "document:" \
#   --rerank_output_path /leonardo_work/IscrC_ECOMA/Braga/tevatron/run.rankllama_negatives_light_${name}.psg.dl20.txt

# done

# CUDA_VISIBLE_DEVICES=0 python /leonardo_work/IscrC_ECOMA/Braga/tevatron/src/tevatron/reranker/driver/rerank.py \
#   --output_dir=temp \
#   --model_name_or_path /leonardo_scratch/fast/IscrC_ECOMA/model_rankllama_repllama_negatives_aug${name} \
#   --tokenizer_name /leonardo_scratch/fast/IscrC_ECOMA/model_rankllama_repllama_negatives_aug${name} \
#   --dataset_path /leonardo_work/IscrC_ECOMA/Braga/tevatron/Results/rerank_input.repllama.psg.dl19.jsonl \
#   --per_device_eval_batch_size 64 \
#   --rerank_max_len 196 \
#   --append_eos_token \
#   --dataset_name json \
#   --query_prefix "query:" \
#   --passage_prefix "document:" \
#   --rerank_output_path /leonardo_work/IscrC_ECOMA/Braga/tevatron/run.rankllama_negatives_light_${name}.psg.dl19.txt

#   CUDA_VISIBLE_DEVICES=0 python /leonardo_work/IscrC_ECOMA/Braga/tevatron/src/tevatron/reranker/driver/rerank.py \
#   --output_dir=temp \
#   --model_name_or_path /leonardo_scratch/fast/IscrC_ECOMA/model_rankllama_repllama_negatives_aug${name} \
#   --tokenizer_name /leonardo_scratch/fast/IscrC_ECOMA/model_rankllama_repllama_negatives_aug${name} \
#   --dataset_path /leonardo_work/IscrC_ECOMA/Braga/tevatron/Results/rerank_input.repllama.psg.dl20.jsonl \
#   --per_device_eval_batch_size 64 \
#   --rerank_max_len 196 \
#   --append_eos_token \
#   --dataset_name json \
#   --query_prefix "query:" \
#   --passage_prefix "document:" \
#   --rerank_output_path /leonardo_work/IscrC_ECOMA/Braga/tevatron/run.rankllama_negatives_light_${name}.psg.dl20.txt






# for name in _score_special_token 
# do

# CUDA_VISIBLE_DEVICES=0 python /leonardo_work/IscrC_ECOMA/Braga/tevatron/src/tevatron/reranker/driver/rerank.py \
#   --output_dir=temp \
#   --model_name_or_path /leonardo_scratch/fast/IscrC_ECOMA/model_rankllama_repllama_negatives_aug_light${name} \
#   --tokenizer_name /leonardo_scratch/fast/IscrC_ECOMA/model_rankllama_repllama_negatives_aug_light${name} \
#   --dataset_path /leonardo_work/IscrC_ECOMA/Braga/tevatron/Results/rerank_input.repllama.psg.dl19.jsonl \
#   --per_device_eval_batch_size 64 \
#   --rerank_max_len 196 \
#   --append_eos_token \
#   --dataset_name json \
#   --query_prefix "query: " \
#   --passage_prefix "document: " \
#   --rerank_output_path /leonardo_work/IscrC_ECOMA/Braga/tevatron/run.rankllama_negatives_light_${name}.psg.dl19.txt

#   CUDA_VISIBLE_DEVICES=0 python /leonardo_work/IscrC_ECOMA/Braga/tevatron/src/tevatron/reranker/driver/rerank.py \
#   --output_dir=temp \
#   --model_name_or_path /leonardo_scratch/fast/IscrC_ECOMA/model_rankllama_repllama_negatives_aug_light${name} \
#   --tokenizer_name /leonardo_scratch/fast/IscrC_ECOMA/model_rankllama_repllama_negatives_aug_light${name} \
#   --dataset_path /leonardo_work/IscrC_ECOMA/Braga/tevatron/Results/rerank_input.repllama.psg.dl20.jsonl \
#   --per_device_eval_batch_size 64 \
#   --rerank_max_len 196 \
#   --append_eos_token \
#   --dataset_name json \
#   --query_prefix "query: " \
#   --passage_prefix "document: " \
#   --rerank_output_path /leonardo_work/IscrC_ECOMA/Braga/tevatron/run.rankllama_negatives_light_${name}.psg.dl20.txt

# done


# for name in _gen_qdrcolon-insieme_truefalse_eos
# do

# CUDA_VISIBLE_DEVICES=0 python /leonardo_work/IscrC_ECOMA/Braga/tevatron/src/tevatron/reranker/driver/rerank.py \
#   --output_dir=temp \
#   --model_name_or_path /leonardo_scratch/fast/IscrC_ECOMA/model_rankllama_repllama_negatives_aug_light${name} \
#   --tokenizer_name /leonardo_scratch/fast/IscrC_ECOMA/model_rankllama_repllama_negatives_aug_light${name} \
#   --dataset_path /leonardo_work/IscrC_ECOMA/Braga/tevatron/Results/rerank_input.repllama.psg.dl19.jsonl \
#   --per_device_eval_batch_size 64 \
#   --generative True \
#   --true_token 'true' \
#   --false_token 'false' \
#   --rerank_max_len 196 \
#   --dataset_name json \
#   --query_prefix "query: " \
#   --passage_prefix "document: " \
#   --rerank_output_path /leonardo_work/IscrC_ECOMA/Braga/tevatron/run.embedding_generative_rankllama_negatives_light_${name}.psg.dl19.txt
# done
  
# CUDA_VISIBLE_DEVICES=0 python /leonardo_work/IscrC_ECOMA/Braga/tevatron/src/tevatron/reranker/driver/rerank.py \
# --output_dir=temp \
# --model_name_or_path /leonardo_scratch/fast/IscrC_ECOMA/model_rankllama_repllama_negatives_aug_light_qdcolon-insieme_eos \
# --tokenizer_name /leonardo_scratch/fast/IscrC_ECOMA/model_rankllama_repllama_negatives_aug_light_qdcolon-insieme_eos \
# --dataset_path /leonardo_work/IscrC_ECOMA/Braga/tevatron/Results/bm25_dl19_results.jsonl \
# --per_device_eval_batch_size 64 \
# --append_eos_token \
# --rerank_max_len 196 \
# --dataset_name json \
# --query_prefix "query: " \
# --passage_prefix "document: " \
# --rerank_output_path /leonardo_work/IscrC_ECOMA/Braga/tevatron/run.bm25_rankllama_public_embedding.psg.dl19.txt
 
 
 # rankllama_negatives_light_${name}
  # CUDA_VISIBLE_DEVICES=0 python /leonardo_work/IscrC_ECOMA/Braga/tevatron/src/tevatron/reranker/driver/rerank.py \
  # --output_dir=temp \
  # --model_name_or_path /leonardo_scratch/fast/IscrC_ECOMA/model_rankllama_repllama_negatives_aug_light${name} \
  # --tokenizer_name /leonardo_scratch/fast/IscrC_ECOMA/model_rankllama_repllama_negatives_aug_light${name} \
  # --dataset_path /leonardo_work/IscrC_ECOMA/Braga/tevatron/Results/bm25_dl20_results.jsonl \
  # --per_device_eval_batch_size 64 \
  # --generative True \
  # --true_token 'true' \
  # --false_token 'false' \
  # --rerank_max_len 196 \
  # --dataset_name json \
  # --query_prefix "query: " \
  # --passage_prefix "document: " \
  # --rerank_output_path /leonardo_work/IscrC_ECOMA/Braga/tevatron/run.bm25_rankllama_negatives_light_${name}.psg.dl20.txt

#done
  #--generative True \
  #--true_token 'true' \
  #--false_token 'false' \
# CUDA_VISIBLE_DEVICES=0 python /leonardo_work/IscrC_ECOMA/Braga/tevatron/src/tevatron/reranker/driver/rerank.py \
#   --output_dir=temp \
#   --model_name_or_path /leonardo_scratch/fast/IscrC_ECOMA/model_rankllama_repllama_negatives_aug_light_qd_all_special_tokens \
#   --tokenizer_name /leonardo_scratch/fast/IscrC_ECOMA/model_rankllama_repllama_negatives_aug_light_qd_all_special_tokens \
#   --dataset_path /leonardo_work/IscrC_ECOMA/Braga/tevatron/Results/rerank_input.repllama.psg.dev.jsonl \
#   --per_device_eval_batch_size 64 \
#   --rerank_max_len 196 \
#   --append_eos_token \
#   --dataset_name json \
#   --query_prefix "query: " \
#   --passage_prefix "document: " \
#   --rerank_output_path /leonardo_work/IscrC_ECOMA/Braga/tevatron/run.rankllama_negatives_light_final.psg.dev.txt


CUDA_VISIBLE_DEVICES=0 python /leonardo_work/IscrC_ECOMA/Braga/tevatron/src/tevatron/reranker/driver/rerank.py \
  --output_dir=temp \
  --model_name_or_path /leonardo_work/IscrC_ECOMA/Braga/tevatron/Llama-2-7b-hf \
  --lora_name_or_path /leonardo_scratch/fast/IscrC_ECOMA/model_rankllama_repllama_negatives_aug_lora_32_random \
  --tokenizer_name /leonardo_work/IscrC_ECOMA/Braga/tevatron/Llama-2-7b-hf \
  --dataset_path /leonardo_work/IscrC_ECOMA/Braga/tevatron/Results/bm25_dl19_results.jsonl \
  --per_device_eval_batch_size 64 \
  --rerank_max_len 196 \
  --dataset_name json \
  --query_prefix "query:" \
  --passage_prefix "document:" \
  --rerank_output_path /leonardo_work/IscrC_ECOMA/Braga/tevatron/run.rankllama_32_negatives_repllama_bm25_fsr.psg.dl19.txt


CUDA_VISIBLE_DEVICES=0 python /leonardo_work/IscrC_ECOMA/Braga/tevatron/src/tevatron/reranker/driver/rerank.py \
  --output_dir=temp \
  --model_name_or_path /leonardo_work/IscrC_ECOMA/Braga/tevatron/Llama-2-7b-hf \
  --lora_name_or_path /leonardo_work/IscrC_ECOMA/Braga/model_rankllama_repllama_negatives_aug_32_rank \
  --tokenizer_name /leonardo_work/IscrC_ECOMA/Braga/tevatron/Llama-2-7b-hf \
  --dataset_path /leonardo_work/IscrC_ECOMA/Braga/tevatron/Results/bm25_dl19_results.jsonl \
  --per_device_eval_batch_size 64 \
  --rerank_max_len 196 \
  --dataset_name json \
  --query_prefix "query:" \
  --passage_prefix "document:" \
  --rerank_output_path /leonardo_work/IscrC_ECOMA/Braga/tevatron/run.rankllama_32_negatives_bm25_bm25_fsr.psg.dl19.txt



CUDA_VISIBLE_DEVICES=0 python /leonardo_work/IscrC_ECOMA/Braga/tevatron/src/tevatron/reranker/driver/rerank.py \
  --output_dir=temp \
  --model_name_or_path /leonardo_work/IscrC_ECOMA/Braga/tevatron/Llama-2-7b-hf \
  --lora_name_or_path /leonardo_work/IscrC_ECOMA/Braga/model_rankllama_repllama_negatives_aug_32_rank \
  --tokenizer_name /leonardo_work/IscrC_ECOMA/Braga/tevatron/Llama-2-7b-hf \
  --dataset_path /leonardo_work/IscrC_ECOMA/Braga/tevatron/Results/rerank_input.repllama.psg.dl19.jsonl \
  --per_device_eval_batch_size 64 \
  --rerank_max_len 196 \
  --dataset_name json \
  --query_prefix "query:" \
  --passage_prefix "document:" \
  --rerank_output_path /leonardo_work/IscrC_ECOMA/Braga/tevatron/run.rankllama_32_negatives_bm25_repllama_fsr.psg.dl19.txt


# CUDA_VISIBLE_DEVICES=0 python /leonardo_work/IscrC_ECOMA/Braga/tevatron/src/tevatron/reranker/driver/rerank.py \
#   --output_dir=temp \
#   --model_name_or_path /leonardo_work/IscrC_ECOMA/Braga/tevatron/Llama-2-7b-hf \
#   --lora_name_or_path /leonardo_scratch/fast/IscrC_ECOMA/model_rankllama_repllama_negatives_aug_lora_32_generative_true \
#   --tokenizer_name /leonardo_work/IscrC_ECOMA/Braga/tevatron/Llama-2-7b-hf \
#   --dataset_path /leonardo_work/IscrC_ECOMA/Braga/tevatron/Results/rerank_input.repllama.psg.dl20.jsonl \
#   --per_device_eval_batch_size 64 \
#   --rerank_max_len 196 \
#   --generative True \
#   --true_token 'true' \
#   --false_token 'false' \
#   --relevant_prefix "relevant:" \
#   --dataset_name json \
#   --query_prefix "query:" \
#   --passage_prefix "document:" \
#   --rerank_output_path /leonardo_work/IscrC_ECOMA/Braga/tevatron/run.rankllama_32_negatives_repllama_generative_true.psg.dl20.txt

# CUDA_VISIBLE_DEVICES=0 python /leonardo_work/IscrC_ECOMA/Braga/tevatron/src/tevatron/reranker/driver/rerank.py \
#   --output_dir=temp \
#   --model_name_or_path /leonardo_work/IscrC_ECOMA/Braga/tevatron/Llama-2-7b-hf \
#   --lora_name_or_path /leonardo_scratch/fast/IscrC_ECOMA/model_rankllama_repllama_negatives_aug_lora_32_generative_true \
#   --tokenizer_name /leonardo_work/IscrC_ECOMA/Braga/tevatron/Llama-2-7b-hf \
#   --dataset_path /leonardo_work/IscrC_ECOMA/Braga/tevatron/Results/rerank_input.repllama.psg.dev.jsonl \
#   --per_device_eval_batch_size 64 \
#   --rerank_max_len 196 \
#   --generative True \
#   --true_token 'true' \
#   --false_token 'false' \
#   --relevant_prefix "relevant:" \
#   --dataset_name json \
#   --query_prefix "query:" \
#   --passage_prefix "document:" \
#   --rerank_output_path /leonardo_work/IscrC_ECOMA/Braga/tevatron/run.rankllama_32_negatives_repllama_generative_true.psg.dev.txt

# CUDA_VISIBLE_DEVICES=0 python /leonardo_work/IscrC_MOSAICIR/Braga/tevatron/src/tevatron/reranker/driver/rerank.py \
#   --output_dir=temp \
#   --model_name_or_path /leonardo_scratch/fast/IscrC_MOSAICIR/model_rankllama_32_gpu_rank_16 \
#   --tokenizer_name /leonardo_work/IscrC_MOSAICIR/Braga/tevatron/Llama-2-7b-hf \
#   --dataset_path /leonardo_work/IscrC_MOSAICIR/Braga/tevatron/rerank_input.repllama.psg.dl19.jsonl \
#   --fp16 \
#   --per_device_eval_batch_size 64 \
#   --rerank_max_len $(( 32 + 164 )) \
#   --dataset_name json \
#   --query_prefix "query: " \
#   --passage_prefix "document: " \
#   --rerank_output_path /leonardo_work/IscrC_MOSAICIR/Braga/tevatron/run.rankllama_32_gpu_rank_16.psg.dl19.txt



# python -m pyserini.eval.trec_eval -c -m ndcg_cut.10 dl19-passage run.rankllama.psg.dl19.trec