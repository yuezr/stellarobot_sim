#!/usr/bin/env bash
# 敏捷球 HORA「一条龙」训练：阶段1跑满后自动拿它最后一个 checkpoint，接阶段2
# （HoraStage2Runner 冻结 teacher 蒸馏）。阶段1不退 0 就不接阶段2。
#
# 用法（在仓库根目录）：
#   bash scripts/train/train_ball_hora_two_stage.sh
#
# 阶段1/2 的 task id 已按球 HORA 写死；顶部 STAGE1_RUN / STAGE2_RUN 是本次的
# run 名（决定落盘目录名）。checkpoint 目录不是手填的——脚本从阶段1的训练输出里
# 抓 train_rsl_rl.py 打印的 "Logging experiment in directory: <dir>"，拿到本次 run
# 的精确目录，再取其 model_<FINAL_ITER>.pt 当 teacher，不会误配到旧 run。
set -uo pipefail

# ---------- 本次 run 配置 ----------
STAGE1_TASK="gaia20_agility_ball_tip_z_slow_hora"
STAGE1_RUN="BallTipPalmX15"
STAGE2_TASK="gaia20_agility_ball_tip_z_slow_hora_s2"
STAGE2_RUN="BallTipPalmX15S2"

PY="env -u PYTHONPATH ./.pixi/envs/deploy/bin/python"
TRAIN="scripts/train/train_rsl_rl.py"

# 训练轮次从 spin_hora_config.py 读（所有自转物体共享一份值），跟任务注册一致——改
# 配置文件即生效，不用在脚本里再改一遍。阶段1最后落盘 checkpoint = model_<N-1>.pt
# （runner.py 的 terminal ``model_{N-1}.pt`` 约定），下面据此算 FINAL_ITER 去抓 teacher。
STAGE1_ITERS="$($PY -c \
  "from stella_reorientation.tasks.tip_spin.config.gaia20_hand import spin_hora_config as c; print(c.SPIN_STAGE1_MAX_ITERATIONS)")"
STAGE2_ITERS="$($PY -c \
  "from stella_reorientation.tasks.tip_spin.config.gaia20_hand import spin_hora_config as c; print(c.SPIN_STAGE2_MAX_ITERATIONS)")"
FINAL_ITER=$((STAGE1_ITERS - 1))

# 本机无 wandb key，离线模式必须带，否则卡登录报错退出。
export WANDB_MODE=offline

# ---------- 阶段1 ----------
echo "=== [stage1] $STAGE1_TASK  ($STAGE1_RUN) ==="
STAGE1_LOG="$(mktemp)"
set +e
$PY "$TRAIN" --task "$STAGE1_TASK" "agent.run_name=$STAGE1_RUN" \
  "agent.max_iterations=$STAGE1_ITERS" 2>&1 | tee "$STAGE1_LOG"
STAGE1_RC="${PIPESTATUS[0]}"
set -e
if [ "$STAGE1_RC" -ne 0 ]; then
  echo "!!! [stage1] 失败（退出码 $STAGE1_RC），不接阶段2。" >&2
  rm -f "$STAGE1_LOG"
  exit "$STAGE1_RC"
fi

# 从训练输出抓本次 run 的落盘目录（rank0 打印，见 train_rsl_rl.py 第 86 行）。
LOG_DIR="$(grep -oE 'Logging experiment in directory: .*' "$STAGE1_LOG" \
  | head -1 | sed 's/.*directory: //')"
rm -f "$STAGE1_LOG"

CK1=""
if [ -n "$LOG_DIR" ]; then
  CK1="$LOG_DIR/model_${FINAL_ITER}.pt"
fi
if [ -z "$CK1" ] || [ ! -f "$CK1" ]; then
  # fallback：该 run 目录下 iter 最大的 model_*.pt（grep 抓目录失败时才用）。
  CK1="$(ls -1 "logs/rsl_rl/${STAGE1_TASK}"/*_${STAGE1_RUN}/model_*.pt \
    2>/dev/null | sort -V | tail -1)"
fi
if [ -z "$CK1" ] || [ ! -f "$CK1" ]; then
  echo "!!! 找不到阶段1最终 checkpoint（期望 model_${FINAL_ITER}.pt）。" >&2
  exit 1
fi
echo "=== [stage1] 完成，teacher_checkpoint = $CK1 ==="

# ---------- 阶段2 ----------
echo "=== [stage2] $STAGE2_TASK  ($STAGE2_RUN) ==="
$PY "$TRAIN" --task "$STAGE2_TASK" \
  "agent.run_name=$STAGE2_RUN" \
  "agent.max_iterations=$STAGE2_ITERS" \
  "agent.algorithm.teacher_checkpoint=$CK1"