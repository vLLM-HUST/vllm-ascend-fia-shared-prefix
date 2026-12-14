#!/bin/bash
set -eu
cd "$(dirname "$0")"
name=$1; shift
export BACKEND="${name:0:1}"
mkdir "$name"
cp *.py *.sh "$name/"
cd "$name"
ln -s ../bin bin
ln -s "../cache-$BACKEND" cache
mkdir -p "../cache-$BACKEND"
date -Ins >started
bash launch.sh "$@" >run.log 2>&1
date -Ins >done
