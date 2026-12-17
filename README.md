# TienKung-Lab · G1 AMP

TienKung-Lab 的 Unitree G1 29 自由度适配。腿部策略输出 12 路动作，腰和双臂由固定姿态控制。当前训练配方为 v9 的中速直行版本。

## 训练后回放

以下片段使用续训至第 15000 轮的策略，在 MuJoCo 平地仿真中录制。三组均给定零侧向速度和零偏航角速度。画面中的速度为指令值。

| 低速直行 · 0.10 m/s | 中速直行 · 0.35 m/s |
| --- | --- |
| ![G1 以 0.10 m/s 指令起步并直行](docs/media/g1-v9-vx010.gif) | ![G1 以 0.35 m/s 指令直行](docs/media/g1-v9-vx035.gif) |

**起步与停车** · 前进指令从 0 提升到 0.10 m/s，再归零。

![G1 从零指令起步到 0.10 m/s 再停车](docs/media/g1-v9-start-stop.gif)

## 云端实操

全程在云端 GPU 实例操作。用云端终端训练和导出，用云端远程桌面看仿真窗口。只有 SSH 时，回放命令加 `--headless`，改看 JSON 报告。仓库提供源码、URDF、MuJoCo XML、网格和 AMP 参考动作，不含训练权重和日志。

**现场演示**可以先跑第 1 节自检和第 2 节的 3 轮短训，再用提前准备好的完整实验目录做第 3 至 7 节。**从零复现**请执行正式训练，按需续训。短训只验证流程，不能据此评价步态。

### 1. 检查云端环境

示例工程目录为 `/root/TienKung-Lab`。已有工程直接进入。首次克隆私有仓库需有访问权限，可执行 `git clone https://github.com/DeepBlue-Labs/TienKung-Lab-G1-AMP.git /root/TienKung-Lab` 到空目录。

验证环境为 Python 3.10、PyTorch 2.5.1+cu118、Isaac Sim 4.5、Isaac Lab 2.1、MuJoCo 3.3.2。以下假设云端已有装好 Isaac Sim 和 Isaac Lab 的 `amp` 环境、TensorBoard 和 tmux。每个新终端先执行这组命令。

```bash
cd /root/TienKung-Lab
conda activate amp
export AMP_PYTHON="$(command -v python)"
G1=legged_lab/scripts/run_g1_guard.sh
nvidia-smi
```

首次在这个环境安装项目时执行 `python -m pip install -e ./rsl_rl -e .`。启动脚本会设置 Torch 和 NVIDIA 动态库路径。首次自检会生成 G1 USD，可能需要多等一会儿。

```bash
bash "$G1" smoke --profile v9 --mid-speed --headless --num_envs 64
```

确认最后的 `[PASS]` 包含 `actor_dim=1020`、`action_dim=12`，超时和重置检查通过。它检查两套仿真的足端几何、观测和动作接口，不更新权重。

### 2. 启动训练

**课堂短训**只跑 3 轮。看到 `New G1 training run` 时记下实验目录，正常结束会保存 `model_2.pt`。

```bash
bash "$G1" train --profile v9 --mid-speed --headless --num_envs 64 \
  --amp-mode after-walking --amp-max-mix 0.05 \
  --max_iterations 3 --run_name g1_guard_v9_demo
```

**正式训练**用独立 tmux 会话运行。4096 是示例并行环境数，显存紧张时可调小，每轮采样量也会改变。不要和短训同时启动。

```bash
tmux new-session -d -s g1_train -c "$PWD" \
  -e "AMP_PYTHON=$AMP_PYTHON" \
  'bash legged_lab/scripts/run_g1_guard.sh train \
    --profile v9 --mid-speed --headless --num_envs 4096 \
    --amp-mode after-walking --amp-max-mix 0.05 \
    --max_iterations 10001 --run_name g1_guard_v9_midspeed_10001'
tmux attach -t g1_train
```

按 `Ctrl+B`，松开后按 `D`，训练会在云端继续。用 `tmux attach -t g1_train` 返回。实例必须保持运行。会话结束后检查权重和日志，单凭会话消失无法判断成功。

- PPO 用仿真采样更新策略。每轮每个环境采样 24 步，4096 个环境合计 98,304 步。
- 课程从重心转移、交替迈步逐渐过渡到速度跟踪。`--mid-speed` 增加 0.25–0.425 m/s 直行起步和减速进入该区间的机会。后期指令范围为前向 −0.10 至 0.50 m/s、侧向 ±0.10 m/s、偏航角速度 ±0.25 rad/s。
- AMP 判别器对照参考动作评价运动风格。`after-walking` 在行走指标持续达标后才对符合条件的正向直行样本逐步混入风格奖励，混合系数上限为 5%。

### 3. 在 TensorBoard 看训练进度

另开云端终端，完成第 1 节的环境激活后运行。用云端远程桌面的浏览器访问 [TensorBoard](http://127.0.0.1:6006/)，或通过平台端口转发访问。按实验名筛选，横轴选 Step。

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

### 4. 选择权重和续训

在云端工程根目录的 Bash 中执行，**输入目标文件前的序号**。后续命令沿用这个终端。换终端时重新执行第 1 节环境设置和下面的选择步骤。

```bash
mapfile -t models < <(find "$PWD/logs/g1_guard_walk" -type f -name 'model_*.pt' | sort -V)
select CKPT in "${models[@]}"; do
  if [[ -f "$CKPT" ]]; then break; fi
done
RUN=$(dirname "$CKPT")
echo "$CKPT"
```

编号从 0 开始。正式训练 10001 轮后选 `model_10000.pt`。默认每 100 轮及结束时保存，每个实验仅保留最近 3 份编号权重。迁移时保留整个实验目录，尤其是 `params/` 和 `control_layout.json`。

**可选续训**。要复现 GIF 的训练轮数，选中 `model_10000.pt` 后执行以下命令。这里的 5000 是追加轮数。程序恢复优化器和课程状态，在新目录写出 `model_15000.pt`。完成后重新执行上面的选择步骤，指向新文件。已有目标权重可直接跳到第 5 节。

```bash
tmux new-session -d -s g1_resume -c "$PWD" \
  -e "AMP_PYTHON=$AMP_PYTHON" -e "CKPT=$CKPT" \
  'bash legged_lab/scripts/run_g1_guard.sh train \
    --profile v9 --mid-speed --headless --num_envs 4096 \
    --resume "$CKPT" --max_iterations 5000 \
    --run_name g1_guard_v9_midspeed_resume_5000'
tmux attach -t g1_resume
```

### 5. 在 Isaac Lab 回放

从云端远程桌面的终端运行。先固定前向 0.10 m/s，侧向和偏航指令为零。显式指定速度，避免默认前向 0.50 m/s 改变对比条件。

```bash
bash "$G1" play --num_envs 1 --checkpoint "$CKPT" \
  --command-x 0.10 --command-y 0 --command-yaw 0 --duration 20 \
  --report "$RUN/play_010.json"
```

观察起步、交替落脚、上身摆动和航向。查看 `fall_resets`、`timeout_resets` 和 `settled_means.vx_m_s`，区分跌倒重置和正常超时。想手动控制可用 `bash "$G1" play --num_envs 1 --checkpoint "$CKPT" --keyboard`，按住 W/S、A/D、Q/E 控制前后、横移、转向，松开归零，Z/X 降档或升档，空格清空指令。

### 6. 用 MuJoCo 做 Sim2Sim

先在云端远程桌面看同一条指令，再用无窗口模式批量测三档速度。这里把 MuJoCo 地面滑动摩擦系数固定为 0.725，便于组间对照。两套仿真的接触模型仍有差异。

```bash
bash "$G1" sim2sim --checkpoint "$CKPT" --command-x 0.10 \
  --duration 20 --friction 0.725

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

**课堂对照**。本项目存档的 `model_15000.pt` 在上述设置下一次离线复测中，0.10 m/s 跑满 60 秒，机体前向均速约 0.14 m/s。0.35 m/s 也跑满 60 秒，但终点的世界坐标 X 只有约 2.37 m。0.50 m/s 在 42.56 秒跌倒。这些结果用于练习读报告，不代表其他训练或实机表现。

键盘演示可用 `bash "$G1" sim2sim --checkpoint "$CKPT" --keyboard --duration 60`。MuJoCo 中按 W/S、A/D 每次增减 0.05 m/s，Q/E 每次增减 0.10 rad/s。**松键后保留指令，按 X 清零**。两个仿真窗口均不能同时使用 `--keyboard` 与 `--headless`。

### 7. 导出并核对策略

v9 的 Sim2Sim 会先导出，再重新加载控制器仿真。只需要导出时用下面的命令，无需图形桌面。它仍依赖 MuJoCo 模型和实验配置。同一实验里换权重会覆盖同名导出物，比较多个版本前请分目录保存。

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

演示交接时将控制器与同次导出的 JSON 一起保存。首次调用及每次独立重启前执行 `reset()`，按 JSON 关节顺序以 20 ms 周期调用。离线检查只验证接口。真机还需传感器接入、电机通信、限位保护、急停和独立安全验证。

## 代码导览

在 [legged_lab/scripts](legged_lab/scripts) 中，`g1_guard_walk.py` 负责训练与回放入口，`g1_guard_cfg.py` 和 `g1_guard_rewards.py` 定义配置和奖励，`g1_guard_commands.py` 处理指令采样，`g1_guard_curriculum.py` 和 `g1_guard_runner.py` 负责课程与学习，`g1_guard_sim2sim.py` 和 `g1_guard_deploy.py` 负责跨仿真回放及控制器导出。

## 许可与来源

基于 TienKung-Lab、Legged Lab、Isaac Lab 和 RSL-RL。项目许可证见 [LICENSE](LICENSE)，RSL-RL 许可证见 [rsl_rl/LICENSE](rsl_rl/LICENSE)，G1 机器人资产许可证见 [LICENSE.unitree_ros](legged_lab/assets/g1_29dof/LICENSE.unitree_ros)。
