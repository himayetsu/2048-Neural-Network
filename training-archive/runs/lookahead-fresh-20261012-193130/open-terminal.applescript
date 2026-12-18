tell application "Terminal"
  activate
  do script "cd ~/Personal/2048 && /usr/bin/caffeinate -i python3 -u ./build/runs/lookahead-fresh-20261012-193130/runner.py"
end tell
