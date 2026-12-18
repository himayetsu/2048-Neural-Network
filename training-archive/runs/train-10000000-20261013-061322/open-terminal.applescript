tell application "Terminal"
  activate
  set trainingTab to do script "cd ~/Personal/2048 && /usr/bin/caffeinate -i python3 -u ./build/runs/train-10000000-20261013-061322/runner.py"
  set custom title of trainingTab to "2048 training to 10M"
end tell
