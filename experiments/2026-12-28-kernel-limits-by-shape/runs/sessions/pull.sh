cd ~/kernel-limits/src; git pull -q --ff-only; echo "$(date -u +%T) at $(git log --format=%h -1) (pulled between runs or during one that has loaded its files)" >> ~/kernel-limits/results/s3/session.log
sed -i 's#^for t in moe/test_deepseek_v41_tilelang_moe #for t in moe/test_deepseek_v41_tilelang_moe quantization/test_deepseek_v41_tilelang_vocab #; s#^go head-tall 100#go head-tall-b 60#' ~/kernel-limits/steps.sh
date -u +%T; tail -3 ~/kernel-limits/results/s3/session.log; grep -E "^for|^go" ~/kernel-limits/steps.sh
grep -vE "TileLang|USDT|control" ~/kernel-limits/results/s3/tile-starts-2.txt | cut -c1-150
