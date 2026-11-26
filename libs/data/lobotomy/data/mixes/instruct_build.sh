#!/bin/sh

hf buckets list hf://buckets/glossia/pretokenized-datasets/instruct/train/preprocessed/$1/$2/Rambley-Tokenizer-v1-16k/ | awk '$NF ~ /\.npy$/ { sub(/^[^\/]*\//, "", $NF); print $NF }' | xargs printf "$1,hf://buckets/glossia/pretokenized-datasets/instruct/train,%s\n" > rambley_16k/$3.txt
