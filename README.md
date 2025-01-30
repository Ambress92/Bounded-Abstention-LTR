Repository for the Learning to Rank Bounded Abstention Problem.

The data can be downloaded from: https://www.microsoft.com/en-us/research/project/mslr/ and https://onedrive.live.com/?authkey=%21ACnoZZSZVfHPJd0&id=8FEADC23D838BDA8%21107&cid=8FEADC23D838BDA8
and should be unzipped in the data/ folder.

To run our experiments, first create the environment using conda:

```bash
conda env create -f env.yml
conda activate baltr
```

Then, for the results run the experiments using:

```bash
python train.py --model $MODEL_NAME
```

where $MODEL_NAME can take values 'xgb', 'lgbm' and 'cat'.
To reproduce the experiments on NDCG, run the following command:

```bash
python train_no_ties.py --model $MODEL_NAME
```

This will reproduce all the results provided in the paper.
