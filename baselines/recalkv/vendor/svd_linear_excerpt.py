# SPDX-License-Identifier: Apache-2.0
# Copyright (c) the ReCalKV authors (XIANGLONGYAN)
# Upstream: https://github.com/XIANGLONGYAN/ReCalKV
# Commit:   ea548d5c6c648316f009770a2e54b80fa16c6b06
# File:     palu/model/modules/svd_linear.py (HSR core functions, excerpt, docstrings removed, logic unchanged)
# License:  Apache-2.0, full text in baselines/LICENSES/RECALKV_LICENSE

import torch


def center_matrix(X):
    return X - torch.mean(X, dim=0)

def compute_gram_matrix(X):
    return torch.mm(X, X.T)

def greedy_grouping(cka_matrix, num_groups=8, group_size=4):
    n = cka_matrix.shape[0]

    groups = [[] for _ in range(num_groups)]

    edges = []
    for i in range(n):
        for j in range(i + 1, n):
            edges.append((cka_matrix[i, j], i, j))

    edges.sort(reverse=True, key=lambda x: x[0])

    head_to_group = [-1] * n

    for cka_value, head1, head2 in edges:
        if head_to_group[head1] == -1 and head_to_group[head2] == -1:
            for group_id in range(num_groups):
                if len(groups[group_id]) < group_size:
                    groups[group_id].append(head1)
                    groups[group_id].append(head2)
                    head_to_group[head1] = group_id
                    head_to_group[head2] = group_id
                    break
        elif head_to_group[head1] != -1 and head_to_group[head2] == -1:
            group_id = head_to_group[head1]
            if len(groups[group_id]) < group_size:
                groups[group_id].append(head2)
                head_to_group[head2] = group_id
        elif head_to_group[head2] != -1 and head_to_group[head1] == -1:
            group_id = head_to_group[head2]
            if len(groups[group_id]) < group_size:
                groups[group_id].append(head1)
                head_to_group[head1] = group_id

    remaining_heads = [i for i in range(n) if head_to_group[i] == -1]

    for group_id in range(num_groups):
        while len(groups[group_id]) < group_size and remaining_heads:
            head = remaining_heads.pop()
            groups[group_id].append(head)
            head_to_group[head] = group_id

    for group_id in range(num_groups):
        while len(groups[group_id]) > group_size:
            extra_head = groups[group_id].pop()
            for other_group_id in range(num_groups):
                if len(groups[other_group_id]) < group_size:
                    groups[other_group_id].append(extra_head)
                    head_to_group[extra_head] = other_group_id
                    break

    return groups
