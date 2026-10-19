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

- *reproduced_results* contains all the reproduces logs and performance on MS MARCO Dev, DL 19 and 20, BEIR of RankLLaMA (public and reproduced ones) and RankQwen.
- *src* contains the codes to reproduce all out training and evaluations.

Each folder contains:

- run files for RepLLaMA and each variant of RankLLaMA, on the following query sets Dev (small), DL 19 and 20, BEIR.
- the log files for the training run of each variant of RankLLaMA and RankQwen

## 1. Reproduce Environment

## 2. Quick Start

## 3. Generate the RepLLaMA negative examples (i.e. the training dataset)

## 4. Train and evaluate scoring-based RankLLaMA and RankQwen

## 5. Train and evaluate GenRankLLaMA and GenRankQwen




