def make_env(name, options):
    if name == "stag_hunt":
        from .stag_hunt import StagHunt
        return StagHunt(**options)
    from smac.env import StarCraft2Env
    from smac.env.starcraft2.maps import smac_maps
    name = options["map_name"]
    registry = smac_maps.get_smac_map_registry()
    if name in ("MMM3", "MMM4") and name not in registry:
        counts = {"MMM3": (11, 13), "MMM4": (12, 14)}
        n_agents, n_enemies = counts[name]
        registry[name] = dict(registry["MMM2"], n_agents=n_agents, n_enemies=n_enemies, limit=150)
        setattr(smac_maps, name, type(name, (smac_maps.SMACMap,), {"filename": name}))
    return StarCraft2Env(**options)
