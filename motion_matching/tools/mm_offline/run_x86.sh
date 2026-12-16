#!/usr/bin/env bash
# t_motion_matching_joy 的 x86 离线测试（不连 cyber、不驱动电机、不需要 bazel）。在带 g++ / yaml-cpp / gtest 的 x86 容器里运行，
# 例如 motion-library-workbench 的 tars-awe-wbc 镜像。编译真实的控制器源码 + lib/mm_core 的 x86-64 静态库，cyber 日志换成 shim/。
#
#   bash tools/mm_offline/run_x86.sh log-replay <输出目录> <运行包名> <真机会话目录>...
#       pad 模式逐位不变：真机会话的手柄输入重新喂给控制器（mm_log_replay.cpp），新写出的 windows.bin / core_ticks.bin /
#       closed_loop.bin 与真机记录逐字节比较。运行包取 lib/mm_core/runtime_packages/<运行包名>/。MM_CORE_REV=<git rev> 时改用
#       该提交的 lib/mm_core（换 SDK 前后对照）；MM_NAV_INTENT=1 时部署 YAML 打开 nav_intent（没有切到 nav 时应与只读手柄逐位相同）。
#   bash tools/mm_offline/run_x86.sh nav-test <输出目录> [MM 实验目录]
#       模拟导航节点发 /nav/mm_intent 的离线测试（nav_intent_test.cc，gtest）。部署 YAML 用实验目录里的那份（默认 mm 链的
#       experiment/t_motion_matching_joy_9ede4fe28fd8e804），只把 log.dir 改到输出目录；运行包须支持 NavIntent。
#
# 退出码：0 全部一致 / 通过；1 有不一致或失败。
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$HERE/../.." && pwd)
MODE=${1:?log-replay | nav-test}
OUT=$(mkdir -p "${2:?输出目录}" && cd "$2" && pwd)
shift 2

MMC=$ROOT/lib/mm_core
if [[ -n "${MM_CORE_REV:-}" ]]; then
  rm -rf "$OUT/mm_core_rev" && mkdir -p "$OUT/mm_core_rev"
  git -C "$ROOT" archive "$MM_CORE_REV" lib/mm_core | tar -x -C "$OUT/mm_core_rev"
  MMC=$OUT/mm_core_rev/lib/mm_core
fi
bash "$MMC/release/check_manifest.sh" "$MMC" > "$OUT/mm_core_manifest.txt"
echo "mm-core $(cat "$MMC/VERSION") from $MMC" | tee "$OUT/mm_core.txt"

# 进程工作目录相当于 /apollo：部署 YAML 里的 modules/ts_wbc/lib/mm_core/... 指向本次使用的 lib/mm_core。
mkdir -p "$OUT/apollo/modules/ts_wbc/lib"
ln -sfn "$MMC" "$OUT/apollo/modules/ts_wbc/lib/mm_core"

SRC=$ROOT/src/controllers/t_motion_matching_joy
CTRL=("$SRC"/*.cpp "$ROOT"/src/common/joy_handler.cpp)
CXX=(g++ -std=c++17 -O2 -D_FORTIFY_SOURCE=2 -Wall -Wextra -I"$HERE/shim" -I"$ROOT/include" -I"$MMC/include")
LINK=("$MMC/lib/x86_64-linux-gnu/libmmr_core.a" -lyaml-cpp -lpthread -lm)

# 部署 YAML（实验目录只放这一个文件）：写到输出目录的 exp/t_mm/，日志写进输出目录。
make_exp() { # <运行包名> [追加的 yaml 行]
  local dst=$OUT/exp/t_mm
  rm -rf "$dst" && mkdir -p "$dst"
  cat > "$dst/t_motion_matching_joy.yaml" <<EOF
runtime_package: "$1"
input_device_profile: "modules/ts_wbc/lib/mm_core/contract/input-device/xbox-wbc-3.json"
log:
  dir: "$OUT/log"
  capacity_mb: 4096
  ring_rows: 65536
  capture: "full"
input_joy_source: "pad"
${2:-}
EOF
  echo "$dst"
}

case $MODE in
log-replay)
  PKG_NAME=${1:?运行包名}; shift
  "${CXX[@]}" "$HERE/mm_log_replay.cpp" "${CTRL[@]}" "${LINK[@]}" -o "$OUT/mm_log_replay"
  EXP=$(make_exp "$PKG_NAME" "$([[ ${MM_NAV_INTENT:-} == 1 ]] && printf 'nav_intent:\n  enabled: true')")
  rc=0
  for s in "$@"; do
    rm -rf "$OUT/log"
    (cd "$OUT/apollo" && MM_OFFLINE_LOG="$OUT/controller.log" "$OUT/mm_log_replay" "$EXP" "$s")
    got=$(dirname "$(find "$OUT/log" -name footer.json | head -1)")
    name=$(basename "$s")
    for b in windows.bin core_ticks.bin closed_loop.bin; do
      a=$(sha256sum < "$s/$b" | cut -c1-64); c=$(sha256sum < "$got/$b" | cut -c1-64)
      if [[ $a == "$c" ]]; then r=identical; else r=DIFFERS; rc=1; fi
      echo "$name $b $r rows=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["rows"][sys.argv[2]])' "$got/footer.json" "$b") sha256=${c:0:16}" | tee -a "$OUT/result.txt"
    done
    mkdir -p "$OUT/sessions" && rm -rf "$OUT/sessions/$name" && mv "$got" "$OUT/sessions/$name"
  done
  exit $rc ;;
nav-test)
  EXP_SRC=${1:-$ROOT/experiment/t_motion_matching_joy_9ede4fe28fd8e804}
  "${CXX[@]}" "$HERE/nav_intent_test.cc" "${CTRL[@]}" "${LINK[@]}" -lgtest -lgtest_main -o "$OUT/nav_test"
  EXP=$OUT/exp/t_mm && rm -rf "$EXP" && mkdir -p "$EXP"
  sed "s#^  dir: .*#  dir: \"$OUT/log\"#" "$EXP_SRC/t_motion_matching_joy.yaml" > "$EXP/t_motion_matching_joy.yaml"
  cd "$OUT/apollo" && MM_OFFLINE_LOG="$OUT/controller.log" MM_NAV_TEST_EXP="$EXP" "$OUT/nav_test" --gtest_output="xml:$OUT/nav_test.xml" ;;
*) echo "unknown mode $MODE" >&2; exit 2 ;;
esac
