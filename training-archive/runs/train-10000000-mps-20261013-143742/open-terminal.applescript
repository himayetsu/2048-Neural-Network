tell application "Terminal"
  activate
  set trainingTab to do script "cd ~/Personal/2048 && /usr/bin/caffeinate -i python3 -u ./build/runs/train-10000000-mps-20261013-143742/runner.py"
  set custom title of trainingTab to "2048 GPU training to 10M"
end tell
