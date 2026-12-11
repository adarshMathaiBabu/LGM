"""Implements an abstract coupling flow with two instantiations: NICE and Glow.

Historically, there was RealNVP in-between, but Glow is both somewhat simpler and more powerful, so
we go straight there.
"""
from .base import Bounded, CouplingFlow, Exp, Softplus
from .glow import GlowFlow
from .nice import NiceFlow
