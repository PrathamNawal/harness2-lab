#!/usr/bin/env bash
# Start a free open model on this machine, with an OpenAI-compatible address (default port 8099).
# usage: scripts/local_model.sh gpt-oss-20b|qwen-4b|granite-7b
# Everything is pinned: the llama.cpp build by tag, the weights by sha256.
set -euo pipefail
NAME=${1:-gpt-oss-20b}; DIR=${LOCAL_MODEL_DIR:-$HOME/.cache/local-model}; PORT=${PORT:-8099}; BUILD=b13721
case $NAME in
  gpt-oss-20b) REPO=ai/gpt-oss;            SHA=c27536640e410032865dc68781d80a08b98f8db5e93575919af8ccc0568aeb4f;;
  qwen-4b)     REPO=ai/qwen3.5;            SHA=00fe7986ff5f6b463e62455821146049db6f9313603938a70800d1fb69ef11a4;;
  granite-7b)  REPO=ai/granite-4.0-h-tiny; SHA=9811e90b0eecf2b194aafad5bb386279f338a45412a9e6f86b718cca6626c495;;
  *) echo "unknown model $NAME" >&2; exit 2;;
esac
mkdir -p "$DIR"; cd "$DIR"
if [ ! -x "llama-$BUILD/llama-server" ]; then
  curl -sSfL "https://github.com/ggml-org/llama.cpp/releases/download/$BUILD/llama-$BUILD-bin-ubuntu-x64.tar.gz" | tar xz
fi
if [ ! -f "$NAME.gguf" ]; then
  TOKEN=$(curl -sSf "https://auth.docker.io/token?service=registry.docker.io&scope=repository:$REPO:pull" | python3 -c 'import json,sys; print(json.load(sys.stdin)["token"])')
  curl -sSfL --retry 4 -H "Authorization: Bearer $TOKEN" -o "$NAME.part" "https://registry-1.docker.io/v2/$REPO/blobs/sha256:$SHA"
  echo "$SHA  $NAME.part" | sha256sum -c - >/dev/null && mv "$NAME.part" "$NAME.gguf"
fi
LD_LIBRARY_PATH="$DIR/llama-$BUILD" nohup "llama-$BUILD/llama-server" -m "$NAME.gguf" -a "$NAME" --host 127.0.0.1 --port "$PORT" \
  -c "${CTX:-32768}" -np "${SLOTS:-2}" -t "${THREADS:-$(nproc)}" --jinja --cache-reuse 256 > server.log 2>&1 &
for _ in $(seq 180); do curl -sf "http://127.0.0.1:$PORT/health" >/dev/null && { echo "$NAME is ready on port $PORT"; exit 0; }; sleep 1; done
tail -20 server.log >&2; exit 1
