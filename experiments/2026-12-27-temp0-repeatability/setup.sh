#!/bin/bash
# setup.sh COMMIT: on a node, this branch's checkout and one spark_ds41 per arm, from Git and the patches here.
set -e
R=~/spark-lab/agents/temp0-repeatability; X=experiments/2026-12-27-temp0-repeatability
mkdir -p $R/{logs,out,pkg,trace}; cd $R
[ -d repo ] || git clone -q --filter=blob:none --no-checkout https://github.com/christopherowen/spark-ds41f.git repo
cd repo; git fetch -q origin "$1"; git checkout -q --detach FETCH_HEAD; git log --oneline -1
for f in nodes-tp1 nodes-switched2; do cp -n ~/projects/spark-ds41f/config/$f.local.json config/ 2>/dev/null || true; done
cp -n ~/projects/spark-ds41f/config/site.json config/ 2>/dev/null || true
for arm in base fix cure trace fixtrace curetrace; do
  rm -rf ../pkg/$arm; mkdir -p ../pkg/$arm
  git archive 89b80720d91 packages/spark_ds41/spark_ds41 | tar x -C ../pkg/$arm
  case $arm in cure*) patch -sp1 -d ../pkg/$arm < $X/capture_sum.patch;; esac
  case $arm in fix*) patch -sp1 -d ../pkg/$arm < $X/pr1506.patch;; esac
  case $arm in *trace) patch -sp1 -d ../pkg/$arm < $X/trace.patch;; esac
  mv ../pkg/$arm/packages/spark_ds41/spark_ds41 ../pkg/$arm/ && rm -r ../pkg/$arm/packages
  echo "$arm $(cd ../pkg/$arm && find . -type f | sort | xargs sha256sum | sha256sum | cut -c1-12)"
done
# Candidate 90 as built needs no package; its fix arm mounts the one file the pull request changes.
rm -rf ../pkg/c90fix; mkdir -p ../pkg/c90fix/packages/spark_ds41/spark_ds41/sampling
docker run --rm --entrypoint cat spark-ds41f:exp-candidate-90-r10k /usr/local/lib/python3.14/dist-packages/spark_ds41/sampling/tilelang_inputs.py > ../pkg/c90fix/packages/spark_ds41/spark_ds41/sampling/tilelang_inputs.py
patch -sp1 -d ../pkg/c90fix < $X/pr1506.patch
mv ../pkg/c90fix/packages/spark_ds41/spark_ds41/sampling/tilelang_inputs.py ../pkg/c90fix/ && rm -r ../pkg/c90fix/packages
echo "c90fix $(sha256sum < ../pkg/c90fix/tilelang_inputs.py | cut -c1-12)"
# Release 1221 with a line that prints the drafter's mask embedding.
F=packages/spark_ds41/spark_ds41/model/dspark.py
rm -rf ../pkg/r1221mask; mkdir -p ../pkg/r1221mask/$(dirname $F)
docker run --rm --entrypoint cat spark-ds41f:exp-tilelang-prefill-r13z12 /usr/local/lib/python3.14/dist-packages/spark_ds41/model/dspark.py > ../pkg/r1221mask/$F
patch -sp1 -d ../pkg/r1221mask < $X/mask_probe.patch
mv ../pkg/r1221mask/$F ../pkg/r1221mask/ && rm -r ../pkg/r1221mask/packages
