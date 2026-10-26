#!/bin/sh

hf buckets list hf://buckets/glossia/pretokenized-datasets/train/preprocessed/$1/$2/Rambley-Tokenizer-v1-16k/ | grep npy | cut -f 10 -d' ' | cut -d'/' -f 2- | xargs printf "$1,hf://buckets/glossia/pretokenized-datasets/train,%s\n" > rambley_16k/$3.txt