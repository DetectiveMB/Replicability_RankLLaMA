# A Reproducibility Study of RankLLaMA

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

## 1. Generate the RepLLaMA negative examples (i.e. the training dataset)

To replicate the dataset used for training RankLLaMA, we randomly select 15 top-200 negatives documents retrieved by RepLLaMA. To replicate the dataset, run the command:

```
python src/tevatron/create_dataset.py
```

To train RankLLaMA with BM25-negatives, as reported in our paper, we rely on the public version the dataset: [Tevatron/msmarco-passage-aug](https://huggingface.co/datasets/Tevatron/msmarco-passage-aug))

## 2. Train and evaluate RankLLaMA, RankMistral RankQwen

## 3. Train and evaluate the Generative versions of RankLLaMA, RankMistral RankQwen

## 4. Train and evaluate GenRankLLaMA and GenRankQwen




