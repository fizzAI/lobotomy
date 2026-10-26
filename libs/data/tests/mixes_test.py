import pytest

from lobotomy.data import DataMix, TokenizerName
from lobotomy.modeling.io import file_exists


def test_olmoe_mix():
    from botocore.exceptions import NoCredentialsError

    paths, labels = DataMix.OLMoE_mix_0824.build("s3://ai2-llm", TokenizerName.dolma2)
    assert len(paths) == len(labels)
    assert (
        paths[-1]
        == "s3://ai2-llm/preprocessed/olmo-mix/danyh-compiled-v1_7/documents/wiki/allenai/dolma2-tokenizer/part-1-00000.npy"
    )

    try:
        assert file_exists(paths[-1])
    except NoCredentialsError:
        pytest.skip("Requires AWS credentials")


def test_dolma17_mix():
    from botocore.exceptions import NoCredentialsError

    paths, labels = DataMix.dolma17.build("s3://ai2-llm", TokenizerName.gpt_neox_olmo_dolma_v1_5)
    assert len(paths) == len(labels)
    assert (
        paths[-1]
        == "s3://ai2-llm/preprocessed/olmo-mix/v1_7-dd_ngram_dp_030-qc_cc_en_bin_001/cc_en_tail/gpt-neox-olmo-dolma-v1_5/part-092-00000.npy"
    )

    try:
        assert file_exists(paths[-1])
    except NoCredentialsError:
        pytest.skip("Requires AWS credentials")


def test_v3_small_ppl_validation_mix():
    from botocore.exceptions import NoCredentialsError

    paths, labels = DataMix.v3_small_ppl_validation.build("s3://ai2-llm", TokenizerName.dolma2)
    assert len(paths) == len(labels)
    assert (
        paths[0]
        == "s3://ai2-llm/eval-data/perplexity/v3_small_dolma2-tokenizer/c4_en/val/part-0-00000.npy"
    )
    assert labels[0] == "c4_en-validation"

    try:
        assert file_exists(paths[-1])
    except NoCredentialsError:
        pytest.skip("Requires AWS credentials")


def test_code_fresh_ppl_validation_mix():
    paths, labels = DataMix.code_fresh_ppl_validation.build(
        "s3://ai2-llm-public", TokenizerName.dolma2
    )
    assert len(paths) == len(labels)
    assert (
        paths[0]
        == "s3://ai2-llm-public/eval-data/perplexity/code_fresh_0825_1225_dolma2-tokenizer/blade/val/part-0-00000.npy"
    )
    assert labels[0] == "code_fresh_blade-validation"


@pytest.mark.parametrize(
    "name,label,count",
    [
        ("dclm", "dclm-baseline-1.0", 247),
        ("wildai", "wildai-human", 1822),
        ("fineweb", "ultra-fineweb-l3-qa-en", 1304),
        ("code", "ultradata-code-l2-py", 344),
        ("math", "ultradata-math-l2", 376),
        ("finewiki", "finewiki", 24),
    ],
)
def test_fizzmaxxing_v2_individual_sources(name, label, count):
    mix = DataMix(f"fizzmaxxing_v2_{name}")
    paths, labels = mix.build("/unused", TokenizerName.rambley_v1_16k)
    assert len(paths) == len(set(paths)) == count
    assert labels == [label] * count
    prefix = (
        "hf://buckets/allura-forge/tokenized_pretraining_datasets/train/"
        f"preprocessed/{label}/v1/Rambley-Tokenizer-v1-16k/"
    )
    assert all(path.startswith(prefix) and path.endswith(".npy") for path in paths)
    combined_paths, combined_labels = DataMix.fizzmaxxing_v2.build(
        "/unused", TokenizerName.rambley_v1_16k
    )
    assert {p for p, source in zip(combined_paths, combined_labels) if source == label} <= set(
        paths
    )
    local_paths, local_labels = mix.build(
        "/local", TokenizerName.rambley_v1_16k, override_roots=True
    )
    assert local_paths == [
        path.replace(prefix, f"/local/preprocessed/{label}/v1/Rambley-Tokenizer-v1-16k/")
        for path in paths
    ]
    assert local_labels == labels
    with pytest.raises(ValueError, match="requires the Rambley"):
        mix.build("/unused", TokenizerName.dolma2)
