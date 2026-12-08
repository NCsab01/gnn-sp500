# GNN stock prediction on the S&P 500

Code of my MSc thesis at BME. Graph neural networks predict the next-day direction of S&P 500 stocks (down / neutral / up) from price and volume features and a rolling correlation graph. Four trading agents are built on top of the predictions.

Every year only the stocks that were index members on 1 January are used, delisted companies included, so the results have no survivorship bias. The models are retrained every year on a 4-year sliding window from 2005 to 2026.

## Contents

```
datas/sp500_pit_collector.py      downloads the index membership and the daily prices
src/gnn/gnn_pipeline/             features, graphs, labels, models, training, HPO, backtest
src/gnn/agents/                   the four agents
src/gnn/pit_walk_forward.ipynb    HPO every 5 years, yearly training, predictions, backtest
src/gnn/agent_0*.ipynb            agent_01 (LangGraph), agent_02 (LLM multi-agent),
                                  agent_03 (hybrid), agent_04 (reinforcement learning)
src/gnn/evaluation_scripts/       agent_01 on the S&P 500 history
src/gnn/run_pit_*.sh              the scripts that ran the experiments on the GPU server
src/gnn/Best_Hyperparameters/     the hyperparameters found for the v2 features
tests/                            backtest, point-in-time, leakage, training and agent tests
```

Models: FastGCN, FastGraphSAGE, FastGAT, RTGCN, HybridLSTMGNN, DiffGraphTransformer and FinanceCost.

## Data

The price data is not included. It comes from Yahoo Finance and Tiingo, and their terms do not allow sharing it. To download it, create a free Tiingo account and run:

```
export TIINGO_API_KEY=<your token>
python datas/sp500_pit_collector.py
```

This writes `datas/sp500_pit/`. The index membership comes from the [fja05680/sp500](https://github.com/fja05680/sp500) repository.

## Running

```
pip install -r requirements.txt
python tests/test_pit.py

cd src/gnn
PIT_MODEL=FastGraphSAGE PIT_FEATURE_SET=v2 jupyter nbconvert --to notebook --execute pit_walk_forward.ipynb
bash run_pit_all_models.sh v2
```

`test_backtest.py` and `test_pit.py` run without any data. The other tests need data that is not in the repository: `test_leakage.py`, `test_training.py` and `test_graph_ablation.py` use the earlier 15-year price file (`all_ohlcv_15y.parquet`), and some of the agent and direction tests use the downloaded prices and the model predictions. Without these files those tests fail or are skipped.

The experiments ran on a V100 GPU. agent_02 and agent_03 need a local [Ollama](https://ollama.com) server with `qwen2.5:14b`.
