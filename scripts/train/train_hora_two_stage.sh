#!/usr/bin/env bash
# HORA「一条龙」训练（通用，对象从 spin_object 注册表派生）：
#   阶段1跑满后自动拿它最后一个 checkpoint，接阶段2（HoraStage2Runner 冻结 teacher
#   蒸馏）。阶段1不退 0 就不接阶段2。
#
# 用法（在仓库根目录）：
#   bash scripts/train/train_hora_two_stage.sh --object agility_ball
#   bash scripts/train/train_hora_two_stage.sh --object cube --run CubeTipSlowHora2
#
# task id / 默认 run 名从 spin_object.get_spin_object(<object>) 派生，训练轮次读共享
# spin_hora_config.SPIN_STAGE*_MAX_ITERATIONS（所有自转物体统一），注册新物体后本脚本
# 不用改。--run 可选，覆盖本次阶段1的 run 名（阶段2 = 它 + "S2"），缺省用
# spec.hora_run_name + "1"。
#
# checkpoint 目录不是手填的——脚本从阶段1的训练输出里抓 train_rsl_rl.py 打印的
# "Logging experiment in directory: <dir>"，拿到本次 run 的精确目录，再取其
# model_<FINAL_ITER>.pt 当 teacher，不会误配到旧 run。
set -uo pipefail

PY="env -u PYTHONPATH ./.pixi/envs/deploy/bin/python"
TRAIN="scripts/train/train_rsl_rl.py"

# ---------- 参数解析 ----------
OBJECT=""
RUN_OVERRIDE=""
while [ "$#" -gt 0 ]; do
  case "$1" in
    --object) OBJECT="${2:?--object 需要一个物体名}"; shift 2 ;;
    --run)    RUN_OVERRIDE="${2:?--run 需要一个 run 名}"; shift 2 ;;
    *)
      echo "未知参数: $1" >&2
      echo "用法: $0 --object <name> [--run <run名>]" >&2
      exit 2
      ;;
  esac
done
if [ -z "$OBJECT" ]; then
  echo "用法: $0 --object <name> [--run <run名>]" >&2
  echo "可训练物体（SPIN_CHAIN_OBJECTS）:" >&2
  $PY -c "import mjlab; from stella_reorientation.assets.objects.inhand_object import spin_object as s; print('  ' + ', '.join(s.SPIN_CHAIN_OBJECTS))" >&2
  exit 2
fi

# ---------- 从注册表派生 ----------
STAGE1_TASK="gaia20_${OBJECT}_tip_z_slow_hora"
STAGE2_TASK="gaia20_${OBJECT}_tip_z_slow_hora_s2"

# 先 `import mjlab`：spin_object 的资产工厂 ``from mjlab.entity import EntityCfg``
# 会触发 mjlab 的 eager task autoload；若让 spin_object 先 import mjlab，会撞上
# 循环导入（mjlab 反向加载 stella_reorientation.tasks → 又 import 半初始化的
# cube_cfg），打印一条 [WARN] 到 stdout 污染下面捕获的值。先 import mjlab 让任务
# 自动注册干净地跑完，再读 spec 就没这条 WARN（训练脚本本就要 import mjlab）。
SPEC_LINE="$($PY -c \
  "import mjlab; from stella_reorientation.assets.objects.inhand_object import spin_object as s; from stella_reorientation.tasks.tip_spin.config.gaia20_hand import spin_hora_config as c; sp=s.get_spin_object('$OBJECT'); print(c.SPIN_STAGE1_MAX_ITERATIONS, c.SPIN_STAGE2_MAX_ITERATIONS, sp.hora_run_name)")"
read -r STAGE1_ITERS STAGE2_ITERS HORA_RUN <<< "$SPEC_LINE"

STAGE1_RUN="${RUN_OVERRIDE:-${HORA_RUN}1}"
STAGE2_RUN="${STAGE1_RUN}S2"
FINAL_ITER=$((STAGE1_ITERS - 1))

# 本机无 wandb key，离线模式必须带，否则卡登录报错退出。
export WANDB_MODE=offline

# ---------- 阶段1 ----------
echo "=== [stage1] $STAGE1_TASK  ($STAGE1_RUN, $STAGE1_ITERS iters) ==="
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

# 从训练输出抓本次 run 的落盘目录（rank0 打印，见 train_rsl_rl.py）。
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
echo "=== [stage2] $STAGE2_TASK  ($STAGE2_RUN, $STAGE2_ITERS iters) ==="
$PY "$TRAIN" --task "$STAGE2_TASK" \
  "agent.run_name=$STAGE2_RUN" \
  "agent.max_iterations=$STAGE2_ITERS" \
  "agent.algorithm.teacher_checkpoint=$CK1"