"""Named registries mapping friendly mix names to :class:`DataMix` values.

Shared by the Fizz pretraining app and experiment drivers. These are the mixes the
Fizz recipe knows how to build; arbitrary :class:`DataMix` values are also accepted
by the underlying builders.
"""

from lobotomy.data.mixes import DataMix

DATA_MIXES = {
    "rambley_16k_pretrain_v1": DataMix.rambley_16k_pretrain_v1,
    "rambley_16k_pretrain_v1.1": DataMix.rambley_16k_pretrain_v1_1,
    "rambley_16k_pretrain_v1.2": DataMix.rambley_16k_pretrain_v1_2,
    "rambley_16k_pretrain_v2": DataMix.rambley_16k_pretrain_v2,
    "rambley_16k_hq_pretrain_v1": DataMix.rambley_16k_hq_pretrain_v1,
    "dclm_edu_1b": DataMix.dclm_edu_1b,
    "openwebtext2": DataMix.openwebtext2,
    "rambley_16k_instruct_no_tools_v1": DataMix.rambley_16k_instruct_no_tools_v1,
    "rambley_16k_synth_decay_v1": DataMix.rambley_16k_synth_decay_v1
}