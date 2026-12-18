tell application "Terminal"
  activate
  do script "cd ~/Personal/2048 && caffeinate -i python3 -u ./build/runs/lookahead-20261012-193130/runner.py"
end tell
