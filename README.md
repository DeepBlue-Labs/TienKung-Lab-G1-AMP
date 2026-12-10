# TienKung-Lab · G1 AMP

TienKung-Lab 的 Unitree G1 29 自由度适配。腿部策略输出 12 路动作，腰和双臂由固定姿态控制。当前训练配方为 v9 的中速直行版本。

## 训练后回放

以下片段使用续训至第 15000 轮的策略，在 MuJoCo 平地仿真中录制。三组均给定零侧向速度和零偏航角速度。画面中的速度为指令值。

| 低速直行 · 0.10 m/s | 中速直行 · 0.35 m/s |
| --- | --- |
| ![G1 以 0.10 m/s 指令起步并直行](docs/media/g1-v9-vx010.gif) | ![G1 以 0.35 m/s 指令直行](docs/media/g1-v9-vx035.gif) |

**起步与停车** · 前进指令从 0 提升到 0.10 m/s，再归零。

![G1 从零指令起步到 0.10 m/s 再停车](docs/media/g1-v9-start-stop.gif)

## 环境

验证环境为 Python 3.10、PyTorch 2.5.1+cu118、Isaac Sim 4.5、Isaac Lab 2.1 和 MuJoCo 3.3.2。在已安装 Isaac Sim / Isaac Lab 的 Python 环境里，从仓库根目录执行：

```bash
python -m pip install -e ./rsl_rl -e .
export AMP_PYTHON="$(command -v python)"
```

## 训练与仿真

```bash
bash legged_lab/scripts/run_g1_guard.sh train \
  --profile v9 --mid-speed --headless --num_envs 4096 \
  --amp-mode after-walking --amp-max-mix 0.05 \
  --max_iterations 10001 --run_name g1_guard_v9_midspeed_10001
```

训练会在 `logs/g1_guard_walk/` 生成权重、环境配置和训练日志。回放时将 `--checkpoint` 指向相应的 `model_N.pt`，同目录下保留训练生成的 `params/` 和 `control_layout.json`。

```bash
bash legged_lab/scripts/run_g1_guard.sh play --num_envs 1 --checkpoint "$CKPT"
bash legged_lab/scripts/run_g1_guard.sh sim2sim --checkpoint "$CKPT" --command-x 0.10 --duration 60
```

仓库包含 G1 的 URDF、MuJoCo XML、网格和 AMP 参考动作。Isaac Lab 首次运行时从 URDF 生成 G1 USD。训练产物通过训练入口单独生成。

## 许可与来源

基于 TienKung-Lab、Legged Lab、Isaac Lab 和 RSL-RL。项目许可证见 [LICENSE](LICENSE)，RSL-RL 许可证见 [rsl_rl/LICENSE](rsl_rl/LICENSE)，G1 机器人资产许可证见 [LICENSE.unitree_ros](legged_lab/assets/g1_29dof/LICENSE.unitree_ros)。
