#!/bin/bash
set -e

trap 'kill $(jobs -p) 2>/dev/null' EXIT

cd /workspace/backend
uvicorn main:app --host 0.0.0.0 --port 8000 --reload &
BACKEND_PID=$!

sleep 2

if ! kill -0 $BACKEND_PID 2>/dev/null; then
  echo "Backend failed to start"
  exit 1
fi

echo "Backend running on :8000"

cd /workspace/frontend
npx vite --port 5173 --host 0.0.0.0
