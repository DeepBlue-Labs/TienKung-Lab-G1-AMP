# TienKung-Lab G1 AMP

基于 TienKung-Lab 的宇树 G1 29 自由度架拳行走工程。使用 Isaac Lab 和 PPO 训练腿部策略，结合 AMP 参考动作约束步态风格。策略输出 12 维腿部动作，腰和双臂维持预设姿态。支持 TorchScript 导出、Isaac Lab 回放和 MuJoCo 跨仿真验证。

[环境配置](#环境配置)　[训练](#训练)　[选择检查点](#选择检查点)　[导出策略](#导出策略)　[仿真回放](#仿真回放)　[训练后回放](#训练后回放)

仓库包含源码、G1 机器人模型、网格和参考动作。训练日志、检查点和导出文件由运行脚本生成。已有完整实验目录时，配置环境后可直接[选择检查点](#选择检查点)。

## 环境配置

验证环境为 Python 3.10、PyTorch 2.5.1+cu118、Isaac Sim 4.5、Isaac Lab 2.1 和 MuJoCo 3.3.2。以下示例使用 Bash、已有的 `amp` 环境和工程目录 `/root/TienKung-Lab`。其他安装位置请调整路径。

首次获取源码时，使用有仓库访问权限的账号克隆到空目录。已有工程可跳过。

```bash
git clone https://github.com/DeepBlue-Labs/TienKung-Lab-G1-AMP.git /root/TienKung-Lab
```

每次打开新终端时进入工程并设置解释器和脚本路径。启动脚本会配置 Torch 与 NVIDIA 动态库的搜索路径。

```bash
cd /root/TienKung-Lab
conda activate amp
export AMP_PYTHON="$(command -v python)"
G1=legged_lab/scripts/run_g1_guard.sh
nvidia-smi
```

首次安装时，先确保当前环境已配置 Isaac Sim 和 Isaac Lab，再安装工程并自检。首次运行会从 URDF 生成 G1 USD。

```bash
python -m pip install -e ./rsl_rl -e .
bash "$G1" smoke --profile v9 --mid-speed --headless --num_envs 64
```

最后一条 `[PASS]` 应包含 1020 维策略观测和 12 维动作。自检不更新策略权重。

## 训练

### 从零训练

以下命令使用 v9 中速行走配置。根据显存调整 `--num_envs`，降低并行环境数也会减少每轮采样量。参数 `--max_iterations` 指本次运行的更新轮数。

```bash
bash "$G1" train --profile v9 --mid-speed --headless --num_envs 4096 \
  --amp-mode after-walking --amp-max-mix 0.05 \
  --max_iterations 15001 --run_name g1_guard_v9_midspeed
```

- 训练目录为 `logs/g1_guard_walk/<时间戳>_<实验名>/`。从零训练编号从 0 开始，15001 轮完成时保存 `model_15000.pt`。默认每 100 轮和训练结束时保存，每个实验保留最近 3 份编号检查点。
- `--mid-speed` 增加 0.25–0.425 m/s 直行起步和减速进入该区间的采样。后期指令覆盖前向 −0.10 至 0.50 m/s、侧向 ±0.10 m/s、偏航角速度 ±0.25 rad/s。
- `after-walking` 在行走指标持续达标后逐步加入 AMP 风格奖励。该配置对符合条件的正向直行样本使用最高 5% 的混合系数。

远程长训可先执行 `tmux new -s g1_train`，在会话内设置环境并运行训练命令。按 `Ctrl+B`，松开后按 `D` 分离会话。执行 `tmux attach -t g1_train` 返回。远程实例需保持运行。

### TensorBoard

在另一终端进入工程根目录并激活同一环境，执行以下命令后访问 [TensorBoard](http://127.0.0.1:6006/)。远程运行时使用远程桌面或端口转发。

```bash
python -m tensorboard.main --logdir logs/g1_guard_walk --host 127.0.0.1 --port 6006
```

| 曲线 | 怎么读 |
| --- | --- |
| `Curriculum/next_stage` | 观察是否从 0 升至 1、2。升级取决于表现。 |
| `Curriculum/falls_per_env_second` | 每个环境每秒跌倒次数应整体降低。 |
| `G1/effective_touchdown_rate` | 行走阶段应持续有有效落脚，排除站着不动。 |
| `G1/mid_speed_time_fraction` 和 `G1/mid_speed_vx_mae` | 先确认中速样本占比大于零，再看前向速度平均绝对误差是否下降。 |
| `Curriculum/amp_mix` | 初期为 0，达标后逐步升到 0.05。失去条件时可能归零。 |

## 选择检查点

在工程根目录运行，输入目标文件前的序号。后续命令沿用当前终端中的 `G1`、`RUN` 和 `CKPT`。迁移实验时请连同 `params/` 和 `control_layout.json` 一起保留。

```bash
mapfile -t models < <(find "$PWD/logs/g1_guard_walk" -type f -name 'model_*.pt' | sort -V)
select CKPT in "${models[@]}"; do
  if [[ -f "$CKPT" ]]; then break; fi
done
RUN=$(dirname "$CKPT")
ls -lh "$CKPT" "$RUN/control_layout.json" "$RUN/params/"{env.yaml,agent.yaml,curriculum_config.json,v9_settings.json}
```

### 可选续训

选中兼容的 v9 中速检查点后，以下命令恢复策略、优化器和课程状态，追加 5000 轮并写入新目录。例如，先将从零训练的轮数改为 10001，再从 `model_10000.pt` 续训 5000 轮，最终会得到 `model_15000.pt`。续训后请重新选择新目录的检查点。

```bash
bash "$G1" train --profile v9 --mid-speed --headless --num_envs 4096 \
  --resume "$CKPT" --max_iterations 5000 \
  --run_name g1_guard_v9_midspeed_resume_5000
```

## 导出策略

仅导出时无需图形界面，仍需安装 MuJoCo 并保留模型资源。输出目录为 `$RUN/exported/`。同一实验中切换检查点会覆盖同名导出文件，请按版本另存。

```bash
bash "$G1" sim2sim --checkpoint "$CKPT" --export-only
ls -lh "$RUN/exported/"
```

| 文件 | 用途 |
| --- | --- |
| `model_N.pt` | 实验根目录的训练检查点，用于恢复训练、回放和重新导出。 |
| `exported/g1_guard_policy.pt` | TorchScript Actor，输入 10 帧 × 102 维观测，输出 12 维腿部动作。 |
| `exported/g1_v9_controller.pt` | 有状态的 TorchScript 控制器，包含历史观测、动作滤波和关节映射，输出 29 个关节目标角，单位为弧度。 |
| `exported/g1_v9_controller.json` | 配套接口说明，记录来源、关节顺序、指令范围、控制周期和 PD 参数。 |

控制器和同次生成的 JSON 应配套保存。首次调用及每次独立重启前执行 `reset()`，按 JSON 的关节顺序以 20 ms 周期调用。真机接入还需传感器读取、电机通信、限位保护、急停和独立安全验证。

<details>
<summary>离线检查控制器输入与输出</summary>

用下面的离线检查确认来源、控制周期和输出。五组输入依次是机体系角速度、机体系单位重力方向、速度指令、关节角和关节角速度。此处用默认姿态和零指令做一次推理。

```bash
python - "$CKPT" <<'PY'
import json, sys, torch
from pathlib import Path
ckpt = Path(sys.argv[1])
out = ckpt.parent / 'exported'
meta = json.loads((out / 'g1_v9_controller.json').read_text())
assert meta['checkpoint'] == ckpt.name and abs(meta['sample_period_s'] - 0.02) < 1e-6
assert len(meta['joint_names_input_and_output']) == 29
ctrl = torch.jit.load(str(out / 'g1_v9_controller.pt'), map_location='cpu')
ctrl.reset()
with torch.inference_mode():
    q = torch.tensor(meta['default_joint_positions_rad'], dtype=torch.float32)
    target = ctrl(torch.zeros(3), torch.tensor([0., 0., -1.]), torch.zeros(3), q, torch.zeros(29))
assert target.shape == (29,) and torch.isfinite(target).all()
print('PASS', ckpt.name, meta['sample_period_s'], target.shape)
PY
```

</details>

## 仿真回放

两条命令的 `--checkpoint` 都指向实验根目录的 `model_N.pt`。以下固定前向指令为 0.10 m/s，侧向和偏航指令为零。带窗口运行需要图形桌面，纯终端环境可添加 `--headless`。

### Isaac Lab

```bash
bash "$G1" play --num_envs 1 --checkpoint "$CKPT" \
  --command-x 0.10 --command-y 0 --command-yaw 0 --duration 20
```

添加 `--report "$RUN/play_010.json"` 可记录 `fall_resets`、`timeout_resets` 和 `settled_means.vx_m_s`。使用 `--report` 时需指定大于零的 `--duration`。

### MuJoCo Sim2Sim

```bash
bash "$G1" sim2sim --checkpoint "$CKPT" --friction 0.725 \
  --command-x 0.10 --command-y 0 --command-yaw 0 --duration 20
```

Sim2Sim 会先导出并重新加载控制器，再运行仿真。默认报告为 `$RUN/exported/g1_guard_sim2sim_last_run.json`。查看 `fallen`、`final.time_s`、`mean_forward_velocity_m_s`、`final.world_x_m` 和 `final.world_y_m`，同时检查是否跌倒、运行时长和实际位移。

### 键盘控制

在图形窗口中任选一种模式运行。`--keyboard` 和 `--headless` 不能同时使用。

```bash
bash "$G1" play --num_envs 1 --checkpoint "$CKPT" --keyboard
```

```bash
bash "$G1" sim2sim --checkpoint "$CKPT" --keyboard --duration 60
```

| 模式 | W/S、A/D、Q/E | 停止与调速 |
| --- | --- | --- |
| Isaac Lab | 按住控制前后、横移、转向 | 松开归零，空格清空指令，Z/X 降档或升档 |
| MuJoCo | 每次调整 0.05 m/s、0.05 m/s、0.10 rad/s | 松键保持，按 X 清零 |

<details>
<summary>批量测试不同前向速度并汇总结果</summary>

```bash
for V in 0.10 0.35 0.50; do
  bash "$G1" sim2sim --headless --checkpoint "$CKPT" --command-x "$V" \
    --duration 60 --friction 0.725 --report "$RUN/mj_$V.json"
done
```

在同一终端汇总三份报告，速度单位为 m/s，末帧航向单位为 rad。

```bash
python - "$RUN" <<'PY'
import json, sys
from pathlib import Path
print('cmd   fallen  seconds  mean_vx  world_x  world_y  yaw')
for v in ('0.10', '0.35', '0.50'):
    r = json.loads((Path(sys.argv[1]) / f'mj_{v}.json').read_text())
    f = r['final']
    print(v, r['fallen'], round(f['time_s'], 2), round(r['mean_forward_velocity_m_s'], 3),
          round(f['world_x_m'], 2), round(f['world_y_m'], 2), round(f['yaw_rad'], 3))
PY
```

先查 `fallen` 和 `final.time_s`，再对比 `mean_forward_velocity_m_s`、`final.world_x_m`、`final.world_y_m` 与 `final.yaw_rad`。机体向前走也可能绕圈。报告中的末帧航向以弧度表示，不能代替整段轨迹。

</details>

## 训练后回放

以下片段使用续训至第 15000 轮的策略，在 MuJoCo 平地仿真中录制。三组均给定零侧向速度和零偏航角速度。画面中的速度为指令值。

| 低速直行 · 0.10 m/s | 中速直行 · 0.35 m/s |
| --- | --- |
| ![G1 以 0.10 m/s 指令起步并直行](docs/media/g1-v9-vx010.gif) | ![G1 以 0.35 m/s 指令直行](docs/media/g1-v9-vx035.gif) |

**起步与停车** · 前进指令从 0 提升到 0.10 m/s，再归零。

![G1 从零指令起步到 0.10 m/s 再停车](docs/media/g1-v9-start-stop.gif)

存档模型在平地、滑动摩擦系数 0.725 下的一次 60 秒测试中，0.10 m/s 指令下机体前向均速约 0.14 m/s。0.35 m/s 指令下未跌倒，但终点世界坐标 X 仅为 2.37 m。0.50 m/s 指令下在 42.56 秒跌倒。短片只展示部分仿真过程，不能据此判断全速度范围的稳定性。

## 代码导览

在 [legged_lab/scripts](legged_lab/scripts) 中，`g1_guard_walk.py` 负责训练与回放入口，`g1_guard_cfg.py` 和 `g1_guard_rewards.py` 定义配置和奖励，`g1_guard_commands.py` 处理指令采样，`g1_guard_curriculum.py` 和 `g1_guard_runner.py` 负责课程与学习，`g1_guard_sim2sim.py` 和 `g1_guard_deploy.py` 负责跨仿真回放及控制器导出。

## 许可与来源

基于 TienKung-Lab、Legged Lab、Isaac Lab 和 RSL-RL。项目许可证见 [LICENSE](LICENSE)，RSL-RL 许可证见 [rsl_rl/LICENSE](rsl_rl/LICENSE)，G1 机器人资产许可证见 [LICENSE.unitree_ros](legged_lab/assets/g1_29dof/LICENSE.unitree_ros)。
