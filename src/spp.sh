#!/bin/bash
set -eu
cd data
for i in 0 1 2; do
 for j in A B; do
 "${RTK:-rnx2rtkp}" -p 0 -m 10 -sys G,R,E,C -o "$i$j.pos" "$i$j.obs" "$i.nav" 2>"$i$j.log"
 done
done
wc -l *.pos
head -12 0A.pos
