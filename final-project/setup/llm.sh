#!/bin/bash
# Runs ON THE BOARD (deploy.py copies it to ~/snowq/llm.sh and calls it over SSH).
#
#   llm.sh install [all]   llama.cpp + Qwen2.5-0.5B (all = also Llama-3.2-1B and Qwen2.5-1.5B)
#   llm.sh start [model]   start llama-server on :8085 with models/<model>.gguf (default: current)
#   llm.sh stop | status
#
# llama.cpp runs natively on the board's Debian (not in the app container); the
# Snow-Q app talks to it over local HTTP. Weights are downloaded once; inference
# is fully offline.
set -e
D="$HOME/snowq"
REL=b12930
PORT=8085
mkdir -p "$D/models" "$D/bin"
cd "$D"
export LD_LIBRARY_PATH="$D/bin:$LD_LIBRARY_PATH"

declare -A URL=(
  [qwen2.5-0.5b]=https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/resolve/main/qwen2.5-0.5b-instruct-q4_k_m.gguf
  [llama3.2-1b]=https://huggingface.co/bartowski/Llama-3.2-1B-Instruct-GGUF/resolve/main/Llama-3.2-1B-Instruct-Q4_K_M.gguf
  [qwen2.5-1.5b]=https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/resolve/main/qwen2.5-1.5b-instruct-q4_k_m.gguf
)

get_model() {
  local m=$1
  if [ ! -s "models/$m.gguf" ]; then
    echo "downloading $m ..."
    curl -fL --retry 3 -o "models/$m.gguf.part" "${URL[$m]}" && mv "models/$m.gguf.part" "models/$m.gguf"
  fi
}

install_llama() {
  if bin/llama-server --version >/dev/null 2>&1; then echo "llama-server already installed"; return; fi
  echo "trying the prebuilt llama.cpp $REL (ubuntu-arm64, CPU) ..."
  rm -rf pre && mkdir pre
  if curl -fsSL -o pre/l.tgz "https://github.com/ggml-org/llama.cpp/releases/download/$REL/llama-$REL-bin-ubuntu-arm64.tar.gz" \
     && tar -xzf pre/l.tgz -C pre; then
    srv=$(find pre -name llama-server -type f | head -1)
    cp -a "$(dirname "$srv")"/. bin/
  fi
  if bin/llama-server --version >/dev/null 2>&1; then echo "prebuilt works"; rm -rf pre; return; fi
  echo "prebuilt didn't run here; building from source (~15-25 min, needs sudo for cmake once)"
  command -v cmake >/dev/null || sudo apt-get install -y cmake build-essential git
  [ -d src ] || git clone --depth 1 --branch "$REL" https://github.com/ggml-org/llama.cpp src
  cmake -S src -B src/build -DCMAKE_BUILD_TYPE=Release -DLLAMA_CURL=OFF -DGGML_NATIVE=ON -DBUILD_SHARED_LIBS=OFF
  cmake --build src/build --target llama-server -j4
  cp src/build/bin/llama-server bin/
  bin/llama-server --version
}

case "$1" in
  install)
    df -h "$HOME" | tail -1
    install_llama
    get_model qwen2.5-0.5b
    if [ "$2" = all ]; then get_model llama3.2-1b; get_model qwen2.5-1.5b; fi
    [ -e current ] || echo qwen2.5-0.5b > current
    # start on boot: user systemd service (lingering lets it run without anyone logged in;
    # the board has no cron daemon, so @reboot crontab lines never run)
    loginctl enable-linger "$USER" || true
    mkdir -p "$HOME/.config/systemd/user"
    cat > "$HOME/.config/systemd/user/snowq-llm.service" <<UNIT
[Unit]
Description=Snow-Q LLM (llama-server)
After=network.target

[Service]
ExecStart=$D/llm.sh run
Restart=on-failure
RestartSec=5

[Install]
WantedBy=default.target
UNIT
    systemctl --user daemon-reload
    systemctl --user enable snowq-llm.service
    ls -la models
    ;;
  start)
    [ -n "$2" ] && { get_model "$2"; echo "$2" > current; }
    m=$(cat current 2>/dev/null || echo qwen2.5-0.5b)
    "$0" stop >/dev/null 2>&1 || true
    t0=$(date +%s%N)
    if systemctl --user is-enabled snowq-llm.service >/dev/null 2>&1; then
      systemctl --user restart snowq-llm.service
      for i in $(seq 1 120); do
        if curl -fs "http://127.0.0.1:$PORT/health" >/dev/null 2>&1; then
          echo "llama-server up with $m (systemd), load time $(( ($(date +%s%N) - t0) / 1000000 )) ms"
          ps -o rss= -C llama-server | awk '{printf "RSS %.0f MB\n", $1/1024}'; exit 0; fi
        sleep 0.5
      done
      echo "llama-server didn't come up"; journalctl --user -u snowq-llm -n 20 --no-pager; exit 1
    fi
    # 0.0.0.0: the app's container reaches the board through its gateway, and the laptop
    # benchmark reaches it over Wi-Fi. -np 1: one request at a time; -c 2048: prompt+plan fit.
    nohup bin/llama-server -m "models/$m.gguf" --host 0.0.0.0 --port $PORT -c 2048 -np 1 -t 4 \
          --alias "$m" > llm.log 2>&1 &
    echo $! > llm.pid
    for i in $(seq 1 120); do
      if curl -fs "http://127.0.0.1:$PORT/health" >/dev/null 2>&1; then
        echo "llama-server up with $m, load time $(( ($(date +%s%N) - t0) / 1000000 )) ms"
        ps -o rss= -p "$(cat llm.pid)" | awk '{printf "RSS %.0f MB\n", $1/1024}'
        exit 0
      fi
      sleep 0.5
    done
    echo "llama-server didn't come up; last log lines:"; tail -20 llm.log; exit 1
    ;;
  run)        # foreground, for systemd
    m=$(cat current 2>/dev/null || echo qwen2.5-0.5b)
    exec bin/llama-server -m "models/$m.gguf" --host 0.0.0.0 --port $PORT -c 2048 -np 1 -t 4 --alias "$m"
    ;;
  stop)
    systemctl --user stop snowq-llm.service 2>/dev/null || true
    [ -f llm.pid ] && kill "$(cat llm.pid)" 2>/dev/null; rm -f llm.pid; pkill -f 'bin/llama-server' || true
    ;;
  status)
    if curl -fs "http://127.0.0.1:$PORT/health" >/dev/null; then
      echo "running: $(cat current)"; ps -o rss= -C llama-server | awk '{printf "RSS %.0f MB\n", $1/1024}'
    else echo "not running"; fi
    free -m | head -2; cat /sys/class/thermal/thermal_zone0/temp | awk '{printf "CPU %.1f C\n", $1/1000}'
    ;;
  *) echo "usage: $0 install [all] | start [model] | stop | status"; exit 1;;
esac
