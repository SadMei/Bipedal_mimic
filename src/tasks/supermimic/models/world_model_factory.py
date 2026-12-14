"""Opt-in experimental dynamics; legacy construction is unchanged."""

from .world_model import WorldModel


def build_world_model(*args, world_model_type="mlp", **kwargs):
  if world_model_type == "enlnn_gru":
    from .enlnn import EnergyConstrainedWorldModel

    return EnergyConstrainedWorldModel(*args, **kwargs)
  return WorldModel(*args, world_model_type=world_model_type, **kwargs)
