tell application "Terminal"
  activate
  set trainingTab to do script "cd ~/Personal/2048 && /usr/bin/caffeinate -i python3 -u ./build/runs/AppleTrain-10000000-cpu-20261013-144438/runner.py"
  set custom title of trainingTab to "AppleTrain CPU training to 10M"
end tell
