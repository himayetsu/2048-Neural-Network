tell application "Terminal"
activate
do script "cd ~/Personal/2048 && /usr/bin/caffeinate -i ./build/runs/efficiency-20261012-2311/search-build/search_probe --model ./build/runs/efficiency-20261012-2311/frozen.pt --episodes 500 --seed 4000000 --delay-ms 0 --log ./build/runs/efficiency-20261012-2311/search-evaluation.log --csv ./build/runs/efficiency-20261012-2311/search-evaluation.csv"
end tell
