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
parser.add_argument('--model', type=str, default='rand')
args = parser.parse_args()

logging.basicConfig(filename='./Ecir_runs_rankllama_rep.log',
                        filemode='a',
                        format='%(asctime)s,%(msecs)d %(name)s %(levelname)s %(message)s',
                        datefmt='%Y-%m-%d %H:%M:%S',
                        level=logging.INFO,
                        force = True
                        )
logger = logging.getLogger('main')

model = RepLLama_local.v1_7b()
#model.model.compile()

#rank = RankLlama()

# if args.model == 'rand':
#     rank_rand = RankLlama(peft_model_name='./model_rankllama_repllama_negatives_aug_lora_32_random')
# else:
#     rank_df = RankLlama(peft_model_name='./model_rankllama_repllama_negatives_aug_32_rank')

#dataset = pt.datasets.get_dataset('irds:beir/nfcorpus/test')

# Index title + text
logging.info('START')
#index = PisaIndex(context.path + "/index.pisa")
#    index.index(context.get_corpus_iter())
#    bm25 = index.bm25(num_results=10)

def pipelines(context):
    index = pyterrier_dr.FlexIndex('./repllama_index/' +context.path  +'_index')
#index = pyterrier_dr.FlexIndex('./repllama_index_nfcorpus_local.flex') 
    idx_pipeline = model >> index
    idx_pipeline.index(context.get_corpus_iter())
#idx_pipeline.index(dataset.get_corpus_iter())

    # retr_pipeline = (
    #        model
    #        >> index.retriever(num_results=100)
    #        >> context.text_loader() 
    #        >> rank
    #    )

    # repo_pipeline = (
    #              model
    #              >> index.retriever(num_results=100)
    #              >> context.text_loader() 
    #              >> rank_rep
    #          )

    yield idx_pipeline, 'RepLLaMA'
    #yield retr_pipeline, 'Rep>>Rank'
    #yield repo_pipeline, 'Rep>RRankRan'

results = BEIR_loc_index(pipelines, save_dir="./results_rep", index_dir='index_beir_ecir')
# results = pt.Experiment(
#     [idx_pipeline],
#     dataset.get_topics('text'),
#     dataset.get_qrels(),
#     eval_metrics=[nDCG@10, Recall@100, MRR@10],
#     names=['RepLLaMA'],
#     )
print(results)
logging.info(results)