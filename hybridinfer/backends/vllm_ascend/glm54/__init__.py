"""GLM-5.4 TP8/DP1/EP8, per-rank GLM model calls. No vLLM serving engine."""


def create(config):
    from .rank import DirectRank
    return DirectRank(config)
