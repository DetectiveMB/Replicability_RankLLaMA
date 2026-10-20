from repllama import RepLLama_local 
import pyterrier_dr
from beir_index import BEIR_loc_index
from llama import RankLlama
from rankllama_generative import GenerativeRankLlama
import pyterrier as pt
import torch
from pyterrier.measures import *
#torch.set_float32_matmul_precision('high')
import logging 
import argparse

parser = argparse.ArgumentParser()
parser.add_argument('--model', type=str, default='meta-llama/Llama-2-7b-hf')
parser.add_argument('--peft_model', type=str, default='model_rankllama_classifier')
parser.add_argument('--relevance', type=str, default='scoring')
args = parser.parse_args()


model = RepLLama_local.v1_7b()
if args.relevance == 'generative':
  rank_model = GenerativeRankLlama(tokenizer_name= args.model, peft_model_name=args.peft_model)
elif args.relevance == 'scoring':
  rank_model = RankLlama(tokenizer_name= args.model, peft_model_name=args.peft_model)
else: 
  print('No accepted relevace method')


def pipelines(context):
    index = pyterrier_dr.FlexIndex('./repllama_index/' +context.path  +'_index')
    idx_pipeline = model >> index
    idx_pipeline.index(context.get_corpus_iter())

    retr_pipeline = (
            model
            >> index.retriever(num_results=100)
            >> context.text_loader() 
            >> rank_model
        )

    yield idx_pipeline, 'RepLLaMA'
    yield retr_pipeline, 'RepLLaMA>>RankLLaMA'

results = BEIR_loc_index(pipelines, save_dir="./results_rep", index_dir='./index_beir')
print(results)
