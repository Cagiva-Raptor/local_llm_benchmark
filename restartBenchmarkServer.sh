#!/bin/bash
# Herstart de centrale benchmark-server (poort 8799).
# Gebruikt de LaunchAgent be.dictus.benchmark-server als die bestaat.
# Anders start het script de server zelf op de achtergrond.

cd "$(dirname "$0")" || exit 1

PORT=8799
URL="http://127.0.0.1:$PORT/"
LABEL="be.dictus.benchmark-server"
AGENT="$HOME/Library/LaunchAgents/$LABEL.plist"
LOG="$HOME/Library/Logs/benchmark-server.log"
UID_NR=$(id -u)

if [ -f "$AGENT" ]; then
  echo "Server herstarten via LaunchAgent..."
  launchctl bootout "gui/$UID_NR/$LABEL" 2>/dev/null
  pkill -f "benchmark.py serve" 2>/dev/null
  sleep 1
  if ! launchctl bootstrap "gui/$UID_NR" "$AGENT" 2>/dev/null; then
    launchctl load -w "$AGENT" 2>/dev/null
  fi
  launchctl kickstart -k "gui/$UID_NR/$LABEL" 2>/dev/null
else
  mkdir -p results
  LOG="$(pwd)/results/server.log"
  echo "Oude server stoppen..."
  pkill -f "benchmark.py serve" 2>/dev/null
  for i in $(seq 1 20); do
    pgrep -f "benchmark.py serve" >/dev/null || break
    sleep 0.25
  done
  if pgrep -f "benchmark.py serve" >/dev/null; then
    pkill -9 -f "benchmark.py serve" 2>/dev/null
    sleep 0.5
  fi
  echo "Nieuwe server starten..."
  nohup python3 benchmark.py serve --host 0.0.0.0 --port "$PORT" >> "$LOG" 2>&1 &
fi

for i in $(seq 1 40); do
  if curl -s -m 1 -o /dev/null "$URL"; then
    echo "Server draait op http://$(hostname):$PORT/"
    echo "Logbestand: $LOG"
    exit 0
  fi
  sleep 0.25
done

echo "Fout: de server antwoordt niet op $URL na 10 seconden."
echo "Laatste regels uit $LOG:"
tail -n 20 "$LOG"
exit 1
