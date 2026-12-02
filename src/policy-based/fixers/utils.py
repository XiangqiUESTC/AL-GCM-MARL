import ast

import torch

from .common import conflict_count


def _normalise_names(names):
    if names is None:
        return []
    if isinstance(names, str):
        names = names.strip()
        if not names:
            return []
        try:
            parsed = ast.literal_eval(names)
            if isinstance(parsed, (list, tuple, set)):
                return [str(item) for item in parsed]
            return [str(parsed)]
        except (ValueError, SyntaxError):
            return [item.strip() for item in names.split(",") if item.strip()]
    if isinstance(names, (list, tuple, set)):
        if len(names) == 1 and isinstance(next(iter(names)), str):
            only = next(iter(names)).strip()
            if only.startswith("[") and only.endswith("]"):
                return _normalise_names(only)
        out = []
        for item in names:
            if isinstance(item, (list, tuple, set)):
                out.extend(_normalise_names(item))
            else:
                out.append(str(item))
        return out
    return [str(names)]


def _normalise_groups(groups):
    if groups is None:
        return []
    if isinstance(groups, str):
        groups = groups.strip()
        if not groups:
            return []
        try:
            parsed = ast.literal_eval(groups)
            return _normalise_groups(parsed)
        except (ValueError, SyntaxError):
            return [_normalise_names(groups)]
    if isinstance(groups, (list, tuple, set)):
        groups = list(groups)
        if len(groups) == 1 and isinstance(groups[0], str):
            only = groups[0].strip()
            if only.startswith("[") and only.endswith("]"):
                return _normalise_groups(only)
        out = []
        for group in groups:
            if isinstance(group, str):
                item = group.strip()
                if item.startswith("[") and item.endswith("]"):
                    out.extend(_normalise_groups(item))
                elif item:
                    out.append(_normalise_names(item))
            elif isinstance(group, (list, tuple, set)):
                out.append(_normalise_names(list(group)))
            elif group is not None:
                out.append([str(group)])
        return [list(dict.fromkeys(group)) for group in out if group]
    return [[str(groups)]]


def _sum_fixed_grads(fixed_grads):
    if fixed_grads.dim() > 1:
        return fixed_grads.sum(dim=0)
    return fixed_grads


def layered_fix(decompose_gradients_dict, decompose_gradients_list, args, fixer, param_names_to_fix, *argv, **kwargs):
    info_dict = {}
    fixed_gradients_dict = {}
    names_to_fix = list(dict.fromkeys(_normalise_names(param_names_to_fix)))

    if getattr(args, "union", False) and args.fixer and names_to_fix:
        selected = [name for name in names_to_fix if name in decompose_gradients_dict]
        if selected:
            flat_agent_grads = []
            param_meta = []
            for agent_idx in range(len(decompose_gradients_list)):
                flats = []
                for name in selected:
                    grad = decompose_gradients_dict[name][agent_idx]
                    if agent_idx == 0:
                        param_meta.append((name, grad.shape, grad.numel()))
                    flats.append(grad.reshape(-1))
                flat_agent_grads.append(torch.cat(flats))

            flat_agent_grads = torch.stack(flat_agent_grads)
            fixer.set_grads(flat_agent_grads.clone(), "union")
            fixer.fix_grads()
            fixed_flat = _sum_fixed_grads(fixer.get_grads())
            info_dict["union"] = fixer.get_info()

            offset = 0
            for name, shape, numel in param_meta:
                fixed_gradients_dict[name] = fixed_flat[offset:offset + numel].reshape(shape)
                offset += numel

    for key, value in decompose_gradients_dict.items():
        if key in fixed_gradients_dict:
            continue
        tensored_agent_param = torch.stack(value)
        if key in names_to_fix and args.fixer:
            group_n = tensored_agent_param.shape[0]
            param_shape = tensored_agent_param.shape[1:]
            flat_agent_param = tensored_agent_param.reshape(group_n, -1)
            fixer.set_grads(flat_agent_param.clone(), key)
            fixer.fix_grads()
            fixed_param_grads = _sum_fixed_grads(fixer.get_grads()).reshape(param_shape)
            info_dict[key] = fixer.get_info()
        else:
            fixed_param_grads = tensored_agent_param.sum(dim=0)

        fixed_gradients_dict[key] = fixed_param_grads

    return fixed_gradients_dict, info_dict, decompose_gradients_dict, decompose_gradients_list


def global_fix(decompose_gradients_dict, decompose_gradients_list, args, fixer, *argv, **kwargs):
    info_dict = {}
    param_meta = []
    flat_agent_grads = []

    for agent_idx, agent_grads in enumerate(decompose_gradients_list):
        flats = []
        for name, value in decompose_gradients_dict.items():
            grad = value[agent_idx]
            if agent_idx == 0:
                param_meta.append((name, grad.shape, grad.numel()))
            flats.append(grad.reshape(-1))
        flat_agent_grads.append(torch.cat(flats))

    flat_agent_grads = torch.stack(flat_agent_grads)
    if args.fixer:
        fixer.set_grads(flat_agent_grads.clone(), "global")
        fixer.fix_grads()
        fixed_flat = _sum_fixed_grads(fixer.get_grads())
        info_dict["global"] = fixer.get_info()
    else:
        fixed_flat = flat_agent_grads.sum(dim=0)

    fixed_gradients_dict = {}
    offset = 0
    for name, shape, numel in param_meta:
        fixed_gradients_dict[name] = fixed_flat[offset:offset + numel].reshape(shape)
        offset += numel

    return fixed_gradients_dict, info_dict, decompose_gradients_dict, decompose_gradients_list


def auto_fix(decompose_gradients_dict, decompose_gradients_list, args, fixer, *argv, **kwargs):
    param_groups_to_fix = _normalise_groups(getattr(args, "param_groups_to_fix", []))
    if not param_groups_to_fix:
        return layered_fix(decompose_gradients_dict, decompose_gradients_list, args, fixer, []) + ([], -1)

    if not getattr(args, "union_group", False):
        conflict_times_dict = {}
        for group in param_groups_to_fix:
            for name in group:
                if name in decompose_gradients_dict and name not in conflict_times_dict:
                    grad = decompose_gradients_dict[name]
                    conflict_times_dict[name] = conflict_count(torch.stack(grad)).sum().item()

        mean_conflicts = []
        for group in param_groups_to_fix:
            conflicts = [conflict_times_dict[name] for name in group if name in conflict_times_dict]
            mean_conflicts.append(sum(conflicts) / len(conflicts) if conflicts else -1.0)
    else:
        mean_conflicts = []
        for group in param_groups_to_fix:
            selected = [name for name in group if name in decompose_gradients_dict]
            if not selected:
                mean_conflicts.append(-1.0)
                continue

            flat_by_agent = []
            n_agents = len(next(iter(decompose_gradients_dict.values())))
            for agent_idx in range(n_agents):
                flat_by_agent.append(torch.cat([
                    decompose_gradients_dict[name][agent_idx].reshape(-1)
                    for name in selected
                ]))
            concated = torch.stack(flat_by_agent)
            mean_conflicts.append(conflict_count(concated).sum().item())

    if not mean_conflicts or max(mean_conflicts) < 0:
        return layered_fix(decompose_gradients_dict, decompose_gradients_list, args, fixer, []) + (mean_conflicts, -1)

    max_conflict_index = mean_conflicts.index(max(mean_conflicts))
    fixed = layered_fix(
        decompose_gradients_dict,
        decompose_gradients_list,
        args,
        fixer,
        param_groups_to_fix[max_conflict_index],
    )
    return fixed + (mean_conflicts, max_conflict_index)
