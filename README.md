# RL_optimizer

一个用于 RL 训练/推理任务并行策略搜索的示例工程，支持：
- 算法：GRPO / PPO / DAPO
- 并行维度：TP/DP/PP/CP（可扩展到 EP/MoE）
- 流水线模式：mini_batch_sync / one_step_async / fully_async

## 快速开始

```bash
python main-for_platform.py --config rl_config/example-grpo.yaml --output result.csv
```
