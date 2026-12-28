"""Lets task configs written for this PC's Isaac Lab also load on the older 2.2.0 in RunPod's image.

2.2.0 has one normalization switch for the whole runner (``empirical_normalization``)
instead of one per network. Import this before the task module.
"""
import isaaclab_rl.rsl_rl as rsl

_FIELDS = ("actor_obs_normalization", "critic_obs_normalization")
_requested = {"normalize": False}


def _accept_new_fields(cls) -> None:
    original = cls.__init__

    def __init__(self, *args, **kwargs):
        if any([kwargs.pop(field, False) for field in _FIELDS]):
            _requested["normalize"] = True
        original(self, *args, **kwargs)

    cls.__init__ = __init__


for _name in ("RslRlPpoActorCriticCfg", "RslRlPpoActorCriticRecurrentCfg"):
    _cls = getattr(rsl, _name, None)
    if _cls is not None and _FIELDS[0] not in getattr(_cls, "__dataclass_fields__", {}):
        _accept_new_fields(_cls)


def finish(agent_cfg) -> None:
    if _requested["normalize"]:
        agent_cfg.empirical_normalization = True
