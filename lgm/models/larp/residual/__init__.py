"""LARP variation for residual VQ.

This needs to predict multiple codebook indices for each time step. There are many different ways
this could be done. See this paper for reference: https://arxiv.org/pdf/2306.05284
We use the "delay" pattern, leading to a small increase in time steps (n_codebooks - 1 additional
prediction steps) and a *much* more difficult task for the autoregressor, as it has to predict all
codebooks (at different time steps) in parallel. We found this to inevitably underfit when using
many codebooks, leading to worse samples than using just a simple VQ with one codebook.

Also the code is copy & pasted and then modified. In principle, we could replace the standard LARP
code with this completely, as a regular VQ can be seen as a special case of residual VQ with a
single codebook. But that would needlessly complicate our reference LARP code, so we keep the
residual version quarantined in this separate submodule.
"""
