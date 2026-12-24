# Gaia20 方块重定向 · 两轮虎口奖励与背隙训练

方块在拇指和食指之间向外滑动时，手指可能仍然接触方块，却没能把它推回掌心。第一轮用速度和支撑点数量识别这种风险，第二轮进一步考虑出口方向、方块姿态以及实际接触力的方向。

## 版本与任务

| 训练阶段 | 任务 ID | 主要变化 |
|---|---|---|
| 原模型 4999 | `Gaia20Hand_Reorient` | 保留原有奖励与物理设置 |
| 第一轮奖励对照 | `Gaia20Hand_Reorient_ThumbIndex` | 在原任务上单独开启两项虎口惩罚 |
| 4999 → 5580 | `Gaia20Hand_Reorient_Backlash` | 两项虎口惩罚与指根、底座被动间隙共同参与训练 |
| 5580 → 6080 | `Gaia20Hand_Reorient_BacklashV2` | 升级两项惩罚的计算方式，加入非对称背隙和被动阻尼，继续微调 500 轮 |

三个版本的策略均使用 183 维观测、16 维动作和 20 Hz 控制，价值网络使用 389 维观测。两轮背隙训练的物理步长都是 1 ms，每 50 个物理步更新一次动作。新增传感器供奖励和诊断使用。任务分别注册，可独立回放。

## 第一轮 · 在方块滑出前约束外推和失去支撑

[第一版奖励代码](../src/stella_reorientation/tasks/reorient/mdp/rewards.py) 在手掌坐标系中计算方块的相对速度，扣除手掌平移及转动引起的速度。根据方块所在深度，取拇指、食指从近端关节到指尖的截面，估计虎口位置。

| 负奖励 | 权重 | 触发条件 |
|---|---:|---|
| `thumb_index_outward_speed` | −3 | 方块接近虎口且沿掌面局部 +Y 方向向外速度超过 0.10 m/s。距出口 60 mm 内逐渐增强，速度项在 0.40 m/s 饱和 |
| `thumb_index_support_loss` | −6 | 方块中心距出口 30 mm 内并向外运动。手掌和每根手指各算一处支撑，零处时支撑缺口最大，一处时减半，两处及以上为零 |

五指根部各使用两个同轴被动铰链。接触载荷可以推动指节，电机换向时可以先走完剩余间隙。两种效应共用一份间隙，避免重复叠加空程。训练按回合抽取整手磨损程度和独立的底座磨损程度。第一轮训练参数、回放及续训方法见[方块任务指南第 8、9 节](gaia20_cube_guide_zh.md)。

## 第二轮 · 根据动态出口和接触冲量判断风险

[第二版奖励代码](../src/stella_reorientation/tasks/reorient/mdp/gaia20_exit.py) 保留两项奖励名称与权重，改进以下计算。

1. **出口方向与方块几何。** 根据拇指、食指截面的连线估计向外方向。根据方块实际姿态与尺寸计算沿出口法向和侧向的投影半径。向前预测 0.10 秒，最多外推 35 mm。增加指根边界检查，减少弯指跨过掌心造成的误判。
2. **有效支撑。** 采集一个控制周期内手掌与五指施加在方块上的净力。逐指、逐物理步沿出口方向分解并累计向内和向外的冲量。用向内冲量与方块向外动量、向外冲量两者中的较大值比较，计算支撑缺口。向外挤压的接触不会被计为向内支撑。
3. **过滤弱信号。** 速度、支撑缺口两项原始分数的起罚门槛分别为 0.10 和 0.60。低于门槛的分数归零，其余线性映射到 0 至 1。这里是无量纲分数，独立于速度公式中的物理量。两个惩罚分别加权，诊断中的同时触发只用于观察风险。

[背隙模型](../src/stella_reorientation/tasks/reorient/tooling/gaia20_backlash.py) 同时作了调整。

- 指根总间隙上限按拇指到小指依次为 6°、6°、4.5°、3°、1.5°。第二轮按整手 55%、单指 30%、单轴 15% 加权采样，允许局部磨损。两侧行程占比在 35∶65 到 65∶35 之间变化，加入 0.00025 N·m·s/rad 的黏性阻尼。
- 底座两轴各自采样，总间隙上限 2°。两轮训练均保留约 15% 的零间隙回合。以上范围是仿真假设，尚未通过实物测量标定。

## 60 秒仿真对照

只计每个环境首回合。方块姿态误差小于 0.2 rad 并连续保持 5 个控制步算一次达标。达标后继续换目标，随后触发 `cage_drop` 的回合会同时计入达标和掉块。

| 评测条件 | 模型 | 至少达标一次 | 达标且未掉 | 掉块 | 达标总次数 |
|---|---|---:|---:|---:|---:|
| 原版仿真 | 4999 | 86.77% | 84.86% | 96（4.69%） | 10,661 |
| 原版仿真 | 5580 | 93.51% | 91.41% | 93（4.54%） | 17,347 |
| 原版仿真 | 6080 | 95.56% | 94.29% | 71（3.47%） | 19,880 |
| 第一版磨损 | 4999 | 83.69% | 82.47% | 100（4.88%） | 8,185 |
| 第一版磨损 | 5580 | 91.16% | 89.94% | 93（4.54%） | 14,638 |
| 第一版磨损 | 6080 | 92.38% | 90.87% | 103（5.03%） | 17,355 |
| 第二版磨损与部署近似反馈 | 5580 | 40.58% | 30.93% | 1,017（24.83%） | 2,699 |
| 第二版磨损与部署近似反馈 | 6080 | 49.56% | 36.89% | 1,139（27.81%） | 3,869 |

- 前两组每个模型使用 2,048 个环境，种子 41，保留仿真关节反馈。原版无附加底座和被动间隙，物理步长 10 ms。磨损评测使用水平底座，指根总间隙为 4°、4°、3°、2°、1°，底座两轴各 2°。
- 最后一组每个模型使用 4,096 个环境，种子 41、42 各 2,048 个。同种子匹配初态、目标序列、限位偏置及相机时序。评测配置 `deploy65` 模拟指令回显、零跟踪误差、限幅动作历史、实录角度归一化、可见时段相机延迟与重复帧、EMA 0.65 和预热 0.3 秒。**这套反馈只用于评测，第二轮训练仍使用仿真关节反馈。**
- 同一评测条件下比较模型。部署近似评测中，6080 多完成 1,170 个目标，达标且未掉的比例增加 5.96 个百分点，累计掉块率也增加 2.98 个百分点。两轮微调均涉及多项改动，无法单独归因于奖励。现有记录缺少逐次脱手方向，仍不能确认虎口飞出减少。表中数据均来自仿真。

## 复跑与验证

从仓库根目录运行。需要已安装的 Pixi 默认环境、可用的 CUDA 设备及本地检查点。权重、运行日志和实录数据未随本次代码提交。训练目录名按本地实际文件调整。

### 从 5580 微调到 6080

```bash
unset PYTHONPATH
.pixi/envs/default/bin/python scripts/train/train_rsl_rl.py \
  --task Gaia20Hand_Reorient_BacklashV2 --gpu-ids "[0]" --require-gpu \
  --resume-next --background env.scene.num_envs=8192 \
  agent.save_interval=500 agent.max_iterations=500 \
  agent.run_name=Gaia20_BacklashV2_5580_FT500 \
  agent.logger=tensorboard agent.upload_model=false agent.resume=true \
  agent.load_run=2026-12-15_18-26-35_Gaia20_Backlash_8k \
  agent.load_checkpoint=model_5580.pt agent.algorithm.learning_rate=0.00001 agent.seed=42
```

`--resume-next` 恢复优化器并从下一轮开始。第 5,581 至 6,080 轮期间按间隔保存 6,000，结束时另存 6,080。训练开始后以日志打印的实际学习率为准。

### 冻结策略评测

下例使用第二版物理和配对的仿真反馈（`clean`），无需实录。将 `agent.load_run` 和 `agent.load_checkpoint` 分别换成待测目录和权重。

```bash
unset PYTHONPATH
.pixi/envs/default/bin/python scripts/train/train_rsl_rl.py \
  --validate-only --task Gaia20Hand_Reorient_BacklashV2 --level-mount \
  --gpu-ids "[0]" --require-gpu --feedback-case clean \
  env.scene.num_envs=2048 agent.resume=true agent.seed=41 \
  agent.load_run=2026-12-18_11-54-15_Gaia20_BacklashV2_5580_FT500 \
  agent.load_checkpoint=model_6080.pt agent.logger=tensorboard agent.upload_model=false
```

复跑表中最后一组时将 `clean` 换成 `deploy65`，分别使用种子 41、42。需要本地的 `logs/gaia20_real_review_20261218/timing_segments.npz` 和 `logs/gaia20_real_review_20261218/Gaia20_5580/policy_samples.npz`。前两组不传 `--feedback-case`，选择相应的任务 ID，原版仿真还需去掉 `--level-mount`。

[评测器](../src/stella_reorientation/tasks/reorient/tooling/gaia20_eval.py) 记录首回合的达标、掉块与完成次数。第二版结果写入 `logs/gaia20_wear_v2/`。[同轨迹奖励诊断](../src/stella_reorientation/tasks/reorient/tooling/gaia20_exit_audit.py) 额外保存四列分数，依次是第一版速度、第一版支撑、第二版速度和第二版支撑。记录的掉块判定时间包含延迟，判定前一秒内的惩罚触发只能提示风险。

### 回归测试

```bash
.pixi/envs/default/bin/python -m pytest -q src/stella_reorientation/tasks/reorient/tests
```
