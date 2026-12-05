# ChainSearch

<img src="assets/institutions.webp" alt="MBZUAI · Mila · RIKEN AIP · Tohoku University" width="500">

Code for the paper **“ChainSearch: A Synthetic Task for Chain-of-Thought and a Study on Reasoning Correctness Directions ”**.

📄 **Paper:** [arXiv:2610.25464](https://arxiv.org/abs/2610.25464)

<p align="center">
  <a href="assets/chainsearch.pdf">
    <img src="assets/chainsearch.webp" alt="ChainSearch task overview" width="56%">
  </a>
</p>

## Overview

`ChainSearch` is a controlled arithmetic reasoning task designed to aid the study of chain-of-thought.

We adapt the well-known "Countdown numbers game"† by introducing a dedicated `BACK` token that makes backtracking explicit in reasoning traces.

We train a 3-million-parameter language model on ChainSearch samples generated using A* search with cost-function heuristics designed to mimic human foresight strategies.

Given a set of numbers and a target value, the objective is to construct an arithmetic expression that equals the target, using each supplied number at most once. The model must combine numbers to reach a target, explore alternative paths, and return to earlier states when it encounters dead ends.

† _Readers unfamiliar with Countdown can consult these mathematical analyses [[1]](https://doc.gold.ac.uk/aisb50/AISB50-S02/AISB50-S2-Colton-paper.pdf), [[2]](https://easychair.org/publications/paper/2L76), [[3]](https://arxiv.org/abs/2508.02900), or watch a demonstration [[4]](https://www.youtube.com/watch?v=pfa3MHLLSWI&t=3s)._

## Running the Experiments

Start by cloning the repository:

```bash
git clone https://github.com/samunaai/chainsearch.git
cd chainsearch
```

The main command flow is provided in [`commands.sh`](commands.sh). Refer to this file for the commands used to run the experiments.

<!-- TODO: Add environment setup and step-by-step instructions from commands.sh. -->

## Support ☕

If you are inspired by this work, please consider citing our paper:

```bibtex
@misc{nwadike2026reasoningcorrectnessdirections,
  title         = {ChainSearch: A Synthetic Task for Chain-of-Thought and a Study on Reasoning Correctness Directions},
  author        = {Munachiso Samuel Nwadike and Zayd M. K. Zuhri and Rifo Genadi and Abzal Nurgazy and Ali Mekky and Alham Fikri Aji and Zangir Iklassov and Kentaro Inui},
  year          = {2026},
  eprint        = {2610.25464},
  archivePrefix = {arXiv},
  primaryClass  = {cs.AI},
  note          = {An earlier version was titled ``On Reasoning Correctness Directions''},
  url           = {https://arxiv.org/abs/2610.25464}
}
```

For assistance, please email [msn307@nyu.edu](mailto:msn307@nyu.edu)
