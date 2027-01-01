"""Named registries mapping friendly mix names to :class:`DataMix` values.

Shared by the Fizz pretraining app and experiment drivers. These are the mixes the
Fizz recipe knows how to build; arbitrary :class:`DataMix` values are also accepted
by the underlying builders.

Keys are the enum member names, so a name cannot drift from the member it selects.
"""

from lobotomy.data.mixes import DataMix

#: Mixes the Fizz recipe accepts as a training mix.
_TRAINING_MIXES = (
    DataMix.rambley_16k_pretrain_v1,
    DataMix.rambley_16k_pretrain_v1_1,
    DataMix.rambley_16k_pretrain_v1_2,
    DataMix.rambley_16k_pretrain_v2,
    DataMix.rambley_16k_pretrain_v3,
    DataMix.rambley_16k_pretrain_v4,
    DataMix.rambley_16k_pretrain_v4_1,
    DataMix.rambley_16k_hq_pretrain_v1,
    DataMix.dclm_edu_1b,
    DataMix.openwebtext2,
    DataMix.rambley_16k_instruct_v1,
    DataMix.rambley_16k_synth_decay_v1,
)

#: Deliberately absent from the training mixes: `rambley_16k_decay_v1` is a decay
#: arrangement of the same shards, and `wildai_ppl_eval` samples training data for
#: perplexity only.
_NOT_TRAINING_MIXES = frozenset({DataMix.rambley_16k_decay_v1, DataMix.wildai_ppl_eval})

DATA_MIXES: dict[str, DataMix] = {mix.name: mix for mix in _TRAINING_MIXES}
