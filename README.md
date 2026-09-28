# RankLLaMA_experiments

This is the virtual appendix for the RankLLaMA replicability paper currently under review.

This repository allows the replication of all results reported in the paper. In particular, it provides:

- Results files for all result tables in the paper
- Scripts to produce the training over MSMARCO
- Scripts to produce the evaluation over MSMARCO Dev (small), DL 19 and 20, BEIR


## Prerequisites 

This guide make us of: 

- PyTerrier using pyterrier_dr plugin for dense indexing and retrieval
- SuiteEval for evaluation
- Tevatron for training RankLLaMA

## Structures 

The folder are as follows: 

- 

Each folder contains:

- run files for RepLLaMA and each variant of RankLLaMA, on the following query sets Dev (small), DL 19 and 20, BEIR.
- the log files for the training run of each variant of RankLLaMA
