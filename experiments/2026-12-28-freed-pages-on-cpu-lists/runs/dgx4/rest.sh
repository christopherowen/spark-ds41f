cd ~/projects/freed-pages; E=experiments/2026-12-28-freed-pages-on-cpu-lists; O=~/freed-pages-runs
mkdir -p $O/prompts; $E/run.sh $O/prompts "one-spark work: freed-pages-on-cpu-lists" prompts
for arm in "before f952a8872d0" "tests e0206f7cc81" "fix b45bd65e9fc"; do set -- $arm; date -u +%T; $E/unit.sh $O/unit-$1.txt $2; done; date -u +%T; echo finished
