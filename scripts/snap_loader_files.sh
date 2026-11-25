#!/bin/bash
# snap.sh PID : open files + mmaps of PID and all its descendants (the loader workers); summarize by path prefix
root=$1
pids="$root $(pgrep -P $root; for c in $(pgrep -P $root); do pgrep -P $c; done)"
echo "processes: $(echo $pids | wc -w)"
{ for p in $pids; do awk '{print $6}' /proc/$p/maps 2>/dev/null | grep -E '^/'; for fd in /proc/$p/fd/*; do readlink $fd 2>/dev/null; done | grep -E '^/'; done; } | sort | uniq -c | sort -rn > /tmp/snap_$$.txt
echo "--- files by class (count of maps+fds)"
awk '{c=$2; if (c ~ /^\/local_data1/) k="LOCAL /local_data1"; else if (c ~ /^\/home\/psk6950\/data/) k="HOME-DATA /home/psk6950/data"; else if (c ~ /^\/home\/psk6950\/MiniWorld\/.pixi|site-packages|\/lib\/|\.so/) k="python env/libs (/home pixi or system)"; else if (c ~ /^\/home/) k="OTHER /home"; else if (c ~ /^\/(dev|proc|sys|usr|lib|tmp|run|etc|var|opt)/) k="system"; else k="other"; n[k]+=$1} END{for(k in n) print n[k], k}' /tmp/snap_$$.txt
echo "--- data files (.mdb/.lmdb/.arrow/.tsv/.a3m/.cif) with their directory prefix:"
grep -E '\.(mdb|lmdb|arrow|tsv|a3m|json)$' /tmp/snap_$$.txt | awk '{print $2}' | sed -E 's|/shards/[0-9]+\.lmdb|/shards/N.lmdb|' | sort | uniq -c | sort -rn | head -40
echo "--- any /home/psk6950/data path:"; grep '/home/psk6950/data' /tmp/snap_$$.txt | head -20; echo "(end)"
rm -f /tmp/snap_$$.txt
