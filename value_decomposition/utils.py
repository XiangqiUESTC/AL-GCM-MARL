import torch


"""
对指定的layers进行梯度修正
agents: agent的列表
layers_to_fix: 要修正的层的索引列表
fixer: 梯度修正器
args, kwargs: 传递给fixer的其他参数
"""
def layered_fix(mac, args, fixer, param_names_to_fix, *argv,**kwargs):
    # 数据结构
    decompose_gradients_list = [] # n_agents x param_group(param_num x param)
    decompose_gradients_dict = {} # param_name -> n_agents × param
    info_dict = {}

     # 提取梯度
    for agent in mac.agents:
        one_agent_param_group = []
        for name, param in agent.named_parameters():
            grad = param.grad
            if grad is None:
                grad = torch.zeros_like(param)
            ## 把该组参数加入decompose_gradients_dict
            # 如果name还不在字典里，就初始化一个空列表
            if name not in decompose_gradients_dict:
                decompose_gradients_dict[name] = []
            # 然后把该组参数加入该键所指向的列表中
            decompose_gradients_dict[name].append(grad)
            ## 把该组参数先加入one_agent_param_group,再加入decompose_gradients_list
            one_agent_param_group.append(grad)

        decompose_gradients_list.append(one_agent_param_group)

    # 只处理那些名称在param_names_to_fix中的参数
    fixed_gradients_dict = {}
    names_to_fix = list(dict.fromkeys(param_names_to_fix or []))

    if getattr(args, "union", False) and args.fixer and names_to_fix:
        # 把选中的这一组参数拼成一个向量做一次修正；没有选中的参数仍按普通求和处理。
        selected = [name for name in names_to_fix if name in decompose_gradients_dict]
        if selected:
            flat_agent_grads = []
            param_meta = []
            for agent_idx, agent in enumerate(mac.agents):
                params = dict(agent.named_parameters())
                flats = []
                for name in selected:
                    param = params[name]
                    grad = param.grad
                    if grad is None:
                        grad = torch.zeros_like(param)
                    if agent_idx == 0:
                        param_meta.append((name, grad.shape, grad.numel()))
                    flats.append(grad.reshape(-1))
                flat_agent_grads.append(torch.cat(flats))

            flat_agent_grads = torch.stack(flat_agent_grads)
            fixer.set_grads(flat_agent_grads.clone(), "union")
            fixer.fix_grads()
            fixed_flat = fixer.get_grads()
            if fixed_flat.dim() > 1:
                fixed_flat = fixed_flat.sum(dim=0)
            info_dict["union"] = fixer.get_info()

            offset = 0
            for name, shape, numel in param_meta:
                fixed_gradients_dict[name] = fixed_flat[offset:offset + numel].reshape(shape)
                offset += numel

    # 遍历所有的参数名称；没被 union 分支处理的参数走原逻辑。
    for key, value in decompose_gradients_dict.items():
        if key in fixed_gradients_dict:
            continue
        if key in names_to_fix and args.fixer:
            # 需要修正的参数，那就把各个agent的梯度加起来送去修正
            tensored_agent_param = torch.stack(value)
            # 记录形状
            group_n = tensored_agent_param.shape[0]
            param_shape = tensored_agent_param.shape[1:]
            tensored_agent_param = tensored_agent_param.reshape(group_n, -1)
            # 设置梯度
            fixer.set_grads(tensored_agent_param.clone(), key)
            # 修正梯度
            fixer.fix_grads()
            # 获取梯度
            fixerd_param_grads = fixer.get_grads()
            if fixerd_param_grads.dim() > 1:
                fixerd_param_grads = fixerd_param_grads.sum(dim=0)
            # 恢复形状
            fixerd_param_grads = fixerd_param_grads.reshape(param_shape)
            # 获取一下修正时获得的信息
            info_dict[key] = fixer.get_info()
        else:
            # 不需要修正或者没有指定fixer参数，那就直接把各个agent的梯度加起来
            tensored_agent_param = torch.stack(value)
            fixerd_param_grads = tensored_agent_param.sum(dim=0)

        # 把结果存起来
        fixed_gradients_dict[key] = fixerd_param_grads
    
    return fixed_gradients_dict, info_dict, decompose_gradients_dict, decompose_gradients_list


def global_fix(mac, args, fixer, *argv, **kwargs):
    decompose_gradients_list = []
    decompose_gradients_dict = {}
    info_dict = {}
    param_meta = []

    for agent_idx, agent in enumerate(mac.agents):
        one_agent_param_group = []
        for name, param in agent.named_parameters():
            grad = param.grad
            if grad is None:
                grad = torch.zeros_like(param)
            if agent_idx == 0:
                param_meta.append((name, param.shape, param.numel()))
            if name not in decompose_gradients_dict:
                decompose_gradients_dict[name] = []
            decompose_gradients_dict[name].append(grad)
            one_agent_param_group.append(grad)
        decompose_gradients_list.append(one_agent_param_group)

    flat_agent_grads = torch.stack([
        torch.cat([grad.reshape(-1) for grad in agent_grads])
        for agent_grads in decompose_gradients_list
    ])

    if args.fixer:
        fixer.set_grads(flat_agent_grads.clone(), "global")
        fixer.fix_grads()
        fixed_flat = fixer.get_grads()
        if fixed_flat.dim() > 1:
            fixed_flat = fixed_flat.sum(dim=0)
        info_dict["global"] = fixer.get_info()
    else:
        fixed_flat = flat_agent_grads.sum(dim=0)

    fixed_gradients_dict = {}
    offset = 0
    for name, shape, numel in param_meta:
        fixed_gradients_dict[name] = fixed_flat[offset:offset + numel].reshape(shape)
        offset += numel

    return fixed_gradients_dict, info_dict, decompose_gradients_dict, decompose_gradients_list


"""
    自动修正梯度的函数
    agents: agent的列表
    fixer: 梯度修正器
    args, kwargs: 传递给fixer的其他参数
"""
def auto_fix(mac, args, fixer, *argv, **kwargs):
    # 数据结构
    decompose_gradients_dict = {} # param_name -> n_agents × param

     # 提取梯度
    for agent in mac.agents:
        one_agent_param_group = []
        for name, param in agent.named_parameters():
            ## 把该组参数加入decompose_gradients_dict
            # 如果name还不在字典里，就初始化一个空列表
            if name not in decompose_gradients_dict:
                decompose_gradients_dict[name] = []
            # 然后把该组参数加入该键所指向的列表中
            decompose_gradients_dict[name].append(param.grad)
            ## 把该组参数先加入one_agent_param_group,再加入decompose_gradients_list
            one_agent_param_group.append(param.grad)
    
    # 计算冲突次数
    conflict_times_dict = {}
    for name, grad in decompose_gradients_dict.items():
        conflict_times_dict[name] = conflict_count(torch.stack(grad)).sum().item()

    # 按组统计平均值
    mean_conflicts = []
    for group in args.param_groups_to_fix:
        conflicts = []
        for name in group:
            conflicts.append(conflict_times_dict[name])
        mean_conflict = sum(conflicts)/len(conflicts)
        mean_conflicts.append(mean_conflict)
    
    top_k = int(getattr(args, "top_k", 1))
    if top_k < 1:
        raise ValueError(f"top_k must be >= 1, got {top_k}")
    top_k = min(top_k, len(args.param_groups_to_fix))

    max_conflict_indices = sorted(
        range(len(mean_conflicts)),
        key=lambda index: mean_conflicts[index],
        reverse=True,
    )[:top_k]

    param_names_to_fix = []
    for index in max_conflict_indices:
        for name in args.param_groups_to_fix[index]:
            if name not in param_names_to_fix:
                param_names_to_fix.append(name)

    fixed_gradients_dict, info_dict, decompose_gradients_dict, decompose_gradients_list = layered_fix(mac, args, fixer, param_names_to_fix)
    
    return fixed_gradients_dict, info_dict, decompose_gradients_dict, decompose_gradients_list, mean_conflicts, max_conflict_indices
        
"""
    仅仅统计冲突次数的函数,按内积小于0的次数来统计
    grads为多个任务的梯度(tensor)
"""
def conflict_count(grads):
    # 生成随机索引
    idx = torch.randperm(len(grads))  # 打乱行索引
    grads = grads[idx]  # 按索引重新排列

    # 参数组数，也是多任务的任务数
    param_group_num = len(grads)

    # 用于记录冲突次数
    proj_nums = torch.zeros(param_group_num, 1)

    def proj_grads(grad_task, proj_num):
            # 获取 grad_task 的设备
            device = grad_task.device
            # 将 proj_num 移动到同一设备
            proj_num = proj_num.to(device=device)
            for k in range(param_group_num):
                inner_product = torch.sum(grad_task * grads[k])
                proj_num += inner_product < 0

            return proj_num
    
    proj_nums = torch.vmap(proj_grads)(grads, proj_nums)
    return proj_nums
