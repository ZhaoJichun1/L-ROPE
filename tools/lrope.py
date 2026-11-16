import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import torch.optim as optim


class AutonomousLoRALayer(nn.Module):

    def __init__(self, linear_layer, r=16, alpha=32, layer_name="Layer", *,
                 patience_limit=3, drop_margin=0.1, proto_ema=0.95, sim_ema=0.95,
                 temperature=0.05, top_k=2, orthogonal_ratio=0.75,
                 orthogonal_decay=0.1, min_orthogonal_ratio=0.20,
                 initial_similarity=0.8, routing_threshold=0.01,
                 usage_count_threshold=0.01, verbose=True):
        super().__init__()
        if not isinstance(r, int) or r < 1 or not isinstance(top_k, int) or top_k < 1:
            raise ValueError('r and top_k must be positive integers')
        if not isinstance(patience_limit, int) or patience_limit < 1:
            raise ValueError('patience_limit must be a positive integer')
        if not math.isfinite(alpha) or alpha < 0 or not math.isfinite(temperature) or temperature <= 0:
            raise ValueError('alpha must be nonnegative and temperature must be positive')
        if not all(0 <= value <= 1 for value in (proto_ema, sim_ema, routing_threshold, usage_count_threshold)):
            raise ValueError('EMA rates and routing thresholds must be in [0, 1]')
        if not 0 <= min_orthogonal_ratio <= orthogonal_ratio <= 1:
            raise ValueError('Expected 0 <= min_orthogonal_ratio <= orthogonal_ratio <= 1')
        if not math.isfinite(orthogonal_decay) or orthogonal_decay < 0:
            raise ValueError('orthogonal_decay must be finite and nonnegative')
        if not math.isfinite(drop_margin) or drop_margin < 0 or not -1 <= initial_similarity <= 1:
            raise ValueError('drop_margin must be nonnegative and initial_similarity must be in [-1, 1]')
        self.top_k = top_k
        self.orthogonal_ratio = orthogonal_ratio
        self.orthogonal_decay = orthogonal_decay
        self.min_orthogonal_ratio = min_orthogonal_ratio
        self.initial_similarity = initial_similarity
        self.routing_threshold = routing_threshold
        self.verbose = verbose
        self.layer_name = layer_name
        self.linear = linear_layer
        self.linear.weight.requires_grad = False
        
        self.r = r
        self.scaling = alpha / r
        
        self.lora_A = nn.ModuleList()
        self.lora_B = nn.ModuleList()
        

        # Each expert retains its own orthogonal rank as the bank grows.
        self.r_orthos = [] 
        
        self.prototypes = []
        self.domain_sim_memory = []
        self.patience_counter = 0
        self.patience_limit = patience_limit
        self.drop_margin = drop_margin

        self.proto_ema = proto_ema
        self.sim_ema = sim_ema
        self.temperature = temperature
        self.needs_optim_rebuild = False

        # Track routing usage per expert for lifetime-normalized pruning scores.
        self.expert_usage_weight_sum = []
        self.expert_usage_count = []
        self.expert_birth_step = []
        self.forward_step = 0
        self.usage_count_threshold = usage_count_threshold


    def spawn_new_expert(self, trigger_proto, init_from_idx=None, device='cuda'):


        K = len(self.lora_A)  

        # Reduce the orthogonal rank allocation as the expert bank grows.
        current_ratio = max(self.min_orthogonal_ratio, self.orthogonal_ratio - self.orthogonal_decay * K)
        current_r_ortho = int(self.r * current_ratio)
        self.r_orthos.append(current_r_ortho)


        
        A = nn.Linear(self.linear.in_features, self.r, bias=False).to(device=device, dtype=self.linear.weight.dtype)
        B = nn.Linear(self.r, self.linear.out_features, bias=False).to(device=device, dtype=self.linear.weight.dtype)
        
        # Initialize a new expert from the closest existing expert when available.
        if init_from_idx is not None and init_from_idx < len(self.lora_A):
            # Copy a compressed expert into the leading rows of the full-rank pair.
            old_A = self.lora_A[init_from_idx].weight.data
            old_B = self.lora_B[init_from_idx].weight.data
            copied_rank = min(self.r, old_A.shape[0])
            if copied_rank < self.r:
                nn.init.kaiming_uniform_(A.weight, a=math.sqrt(5))
                nn.init.zeros_(B.weight)
            A.weight.data[:copied_rank].copy_(old_A[:copied_rank])
            B.weight.data[:, :copied_rank].copy_(old_B[:, :copied_rank])
        else:
            nn.init.kaiming_uniform_(A.weight, a=math.sqrt(5))
            nn.init.zeros_(B.weight)
            
        
        # Freeze historical experts before enabling the new expert.
        for i in range(len(self.lora_A)):
            self.lora_A[i].weight.requires_grad = False
            self.lora_B[i].weight.requires_grad = False
            
        A.weight.requires_grad = True
        B.weight.requires_grad = True
            
        self.lora_A.append(A)
        self.lora_B.append(B)
        self.prototypes.append(trigger_proto.clone().detach()) 
        self.expert_usage_weight_sum.append(0.0)
        self.expert_usage_count.append(0)
        self.expert_birth_step.append(self.forward_step)
        self.domain_sim_memory.append(self.initial_similarity) 
        self.needs_optim_rebuild = True
        if self.verbose:
            print(f"[{self.layer_name}] Spawning Ortho-LoRA "
                  f"(r_ortho={current_r_ortho}, r_free={self.r - current_r_ortho})")



    def get_regularization_loss(self):
        """Return orthogonality and free-branch L2 penalties."""
        K = len(self.lora_A)
        if K == 0:
            return self.linear.weight.new_zeros(()), self.linear.weight.new_zeros(())
            
        A_new = self.lora_A[-1].weight # [r, in_dim]
        # Split the latest A matrix into orthogonal and free rows for regularization.
        r_o = self.r_orthos[-1]
        
        
        A_new_ortho = A_new[:r_o, :]
        loss_ortho = torch.tensor(0.0, device=A_new.device)

        if K > 1:

            A_hist = torch.cat([self.lora_A[i].weight.detach() for i in range(K - 1)], dim=0)
            correlation = torch.matmul(A_new_ortho, A_hist.T)
            loss_ortho = torch.norm(correlation, p='fro')
                
        
        loss_free_l2 = torch.tensor(0.0, device=A_new.device)
        if r_o < A_new.shape[0]: 
            A_new_free = A_new[r_o:, :]
            
            loss_free_l2 = torch.norm(A_new_free, p=2) 
            
        return loss_ortho, loss_free_l2
    
    def forward(self, x, top_k=None):
        if top_k is None:
            top_k = self.top_k
        self.forward_step += 1
        base_out = self.linear(x)
        batch_proto = x.mean(dim=(0, 1)).detach() if x.dim() == 3 else x.mean(dim=0).detach()
        K = len(self.lora_A)
        
        
        if K == 0:
            self.spawn_new_expert(trigger_proto=batch_proto, device=x.device)
            K, best_idx = 1, 0
            
        protos = torch.stack(self.prototypes)
        sims = F.cosine_similarity(batch_proto.unsqueeze(0), protos, dim=-1)
        max_sim, best_idx = sims.max(dim=0)
        best_idx = best_idx.item()
        
        # Accumulate similarity drops before triggering expert expansion.
        if max_sim.item() < (self.domain_sim_memory[best_idx] - self.drop_margin) and self.training:
            self.patience_counter += 1
            if self.patience_counter >= self.patience_limit:
                self.spawn_new_expert(trigger_proto=batch_proto, init_from_idx=best_idx, device=x.device)
                best_idx, K = len(self.lora_A) - 1, len(self.lora_A)
                self.patience_counter = 0
                sims = F.cosine_similarity(batch_proto.unsqueeze(0), torch.stack(self.prototypes), dim=-1).squeeze(0)
        else:
            self.patience_counter = 0

        self._current_sim = sims.detach().cpu()

        
        # Use temperature-scaled Top-k similarities to weight expert outputs.
        weights = torch.zeros_like(sims)
        topk_vals, topk_indices = sims.topk(min(top_k, K), dim=0)
        soft_weights = F.softmax(topk_vals / self.temperature, dim=0)
        weights.scatter_(0, topk_indices, soft_weights)

        # Count the same routed experts that contribute to the forward update.
        for i, omega in enumerate(weights.detach().cpu().tolist()):
            self.expert_usage_weight_sum[i] += omega
            if omega > self.usage_count_threshold:
                self.expert_usage_count[i] += 1
        
        
        lora_out_sum = 0.0
        for i in range(K):
            w = weights[i].item()
            if w > self.routing_threshold:
                A_weight = self.lora_A[i].weight
                B_weight = self.lora_B[i].weight
                
                out = self.lora_B[i](self.lora_A[i](x))
                lora_out_sum += w * out * self.scaling
                
        
        # Update memory only for the newest expert to preserve historical domains.
        if self.training and best_idx == len(self.lora_A) - 1:
            self.prototypes[best_idx] = self.proto_ema * self.prototypes[best_idx] + (1 - self.proto_ema) * batch_proto
            self.domain_sim_memory[best_idx] = self.sim_ema * self.domain_sim_memory[best_idx] + (1 - self.sim_ema) * sims[best_idx].item()
            
        return base_out + lora_out_sum


def inject_autonomous_moe(model, r=8, layer_kwargs=None, train_encoder_bn=True):
    """Replace transformer MLP linear layers with autonomous LoRA layers."""
    lora_modules = []
    
    # Freeze the backbone before enabling encoder BatchNorm and MLP LoRA weights.
    for p in model.parameters():
        p.requires_grad = False
    
    model_params_lst = []
    for m in model.encoder.modules():
        if train_encoder_bn and isinstance(m, nn.BatchNorm1d):
            for p in m.parameters():
                p.requires_grad = True
            model_params_lst.extend(m.parameters())
        
    layer_kwargs = dict(layer_kwargs or {})
    for index, block in enumerate(model.blocks.blocks):
        block.mlp.fc1 = AutonomousLoRALayer(block.mlp.fc1, r=r,
                                          layer_name=f'blocks.{index}.mlp.fc1', **layer_kwargs)
        block.mlp.fc2 = AutonomousLoRALayer(block.mlp.fc2, r=r,
                                          layer_name=f'blocks.{index}.mlp.fc2', **layer_kwargs)
        lora_modules.extend([block.mlp.fc1, block.mlp.fc2])
        
    return lora_modules, model_params_lst


class LayerWiseCTTAManager(nn.Module):
    def __init__(self, model, r=16, base_lr=5e-4, ortho_lambda=0.1, l2_lambda=0.1,
                 entropy_threshold=1.0, train_encoder_bn=True, optimizer=None,
                 layer_kwargs=None, verbose=True):
        super().__init__()
        self.model = model
        if not math.isfinite(base_lr) or base_lr <= 0:
            raise ValueError('base_lr must be finite and positive')
        if not math.isfinite(entropy_threshold) or entropy_threshold < 0:
            raise ValueError('entropy_threshold must be finite and nonnegative')
        self.entropy_threshold = entropy_threshold
        self.train_encoder_bn = train_encoder_bn
        self.verbose = verbose
        optimizer_config = dict(optimizer or {})
        optimizer_type = optimizer_config.pop('type', 'Adam')
        if optimizer_type not in ('Adam', 'AdamW', 'SGD'):
            raise ValueError('TTA optimizer type must be Adam, AdamW or SGD')
        self.optimizer_class = getattr(optim, optimizer_type)
        self.optimizer_kwargs = dict(optimizer_config.pop('kwargs', {}))
        if optimizer_config or 'lr' in self.optimizer_kwargs:
            raise ValueError('Use optimizer.type, optimizer.kwargs and base_lr for TTA optimization')
        if optimizer_type in ('Adam', 'AdamW'):
            self.optimizer_kwargs.setdefault('betas', (0.9, 0.999))
        # Pass identical layer settings to every injected MLP linear layer.
        self.lora_modules, self.bn_params = inject_autonomous_moe(
            self.model, r=r, layer_kwargs=layer_kwargs, train_encoder_bn=train_encoder_bn)
        self.base_lr = base_lr
        self.ortho_lambda = ortho_lambda #0.1
        self.l2_lambda = l2_lambda
        self.optimizer = None

    def _rebuild_optimizer(self):
        """Rebuild Adam using active LoRA weights and encoder BatchNorm parameters."""
        trainable_params = []
        for m in self.lora_modules:
            for lora_A, lora_B in zip(m.lora_A, m.lora_B):
                if lora_A.weight.requires_grad:
                    trainable_params.extend(lora_A.parameters())
                    trainable_params.extend(lora_B.parameters())
                    
        
        trainable_params.extend(self.bn_params)
        if len(trainable_params) > 0:
            self.optimizer = self.optimizer_class(trainable_params, lr=self.base_lr, **self.optimizer_kwargs)
            if self.verbose:
                print(f">>> Optimizer rebuilt with {len(trainable_params)} active tensors.")
        else:
            self.optimizer = None

    @torch.enable_grad()
    def forward_and_adapt(self, x, labels=None, *args, **kwargs):
        
        self.model.train()
        if not self.train_encoder_bn:
            for module in self.model.encoder.modules():
                if isinstance(module, nn.BatchNorm1d):
                    module.eval()
        outputs, _ = self.model(x, *args, **kwargs)
        
        
        # Register newly spawned LoRA parameters with the optimizer.
        needs_rebuild = any(m.needs_optim_rebuild for m in self.lora_modules)
        
        if needs_rebuild or self.optimizer is None:
            self._rebuild_optimizer()
            
            for m in self.lora_modules:
                m.needs_optim_rebuild = False
                
        
        # Select confident predictions for entropy minimization without label supervision.
        entropy = -(outputs.softmax(1) * outputs.log_softmax(1)).sum(1)
        if (entropy < self.entropy_threshold).any():
            loss = entropy[entropy < self.entropy_threshold].mean()

            total_loss_ortho = 0.0
            total_loss_free_l2 = 0.0
            for m in self.lora_modules:
                l_ortho, l_free = m.get_regularization_loss()
                total_loss_ortho += l_ortho
                total_loss_free_l2 += l_free


            loss += self.ortho_lambda * total_loss_ortho + self.l2_lambda * total_loss_free_l2
            loss.backward()
            
            if self.optimizer is not None:
                self.optimizer.step()
                self.optimizer.zero_grad()
        else:
            loss = torch.tensor(0.0)

        return outputs, loss.item()

    @torch.no_grad()
    def prune(self, max_rank=3000, energy_threshold=0.99, min_rank=1,
              usage_mode="count", usage_weight=1.0, uniqueness_weight=0.0,
              min_experts_per_layer=1, protect_trainable=True, verbose=True):
        """Explicitly apply rank compression followed by global expert pruning."""
        # Validate the budget settings before rank compression changes any experts.
        if not isinstance(max_rank, int) or max_rank < 0:
            raise ValueError('max_rank must be a nonnegative integer')
        if usage_mode not in ('omega', 'count'):
            raise ValueError("usage_mode must be 'omega' or 'count'")
        if not isinstance(min_experts_per_layer, int) or min_experts_per_layer < 1:
            raise ValueError('min_experts_per_layer must be a positive integer')
        weight_sum = usage_weight + uniqueness_weight
        if not math.isfinite(weight_sum) or min(usage_weight, uniqueness_weight) < 0 or weight_sum <= 0:
            raise ValueError('Importance weights must be finite, nonnegative and have a positive sum')
        if not 0 < energy_threshold <= 1 or not isinstance(min_rank, int) or min_rank < 1:
            raise ValueError('Expected energy_threshold in (0, 1] and a positive integer min_rank')

        # Skip both pruning stages when the actual total rank is within budget.
        layer_stats = []
        for name, module in self.named_modules():
            if isinstance(module, AutonomousLoRALayer) and len(module.lora_A):
                count = len(module.lora_A)
                rank = sum(_expert_current_rank(module, i) for i in range(count))
                layer_stats.append(dict(module_name=name, experts_before=count,
                                        experts_after=count, rank_after=rank))
        total_rank = sum(layer['rank_after'] for layer in layer_stats)
        if total_rank <= max_rank:
            if verbose:
                print(f'Skip pruning: total rank {total_rank} <= budget {max_rank}')
            return {
                'rank_pruning': [],
                'expert_pruning': dict(usage_mode=usage_mode, max_rank=max_rank,
                                      total_rank_before=total_rank, total_rank_after=total_rank,
                                      num_pruned=0, pruned=[], layers=layer_stats,
                                      budget_satisfied=True),
            }

        rank_stats = prune_all_lora_experts(self, energy_threshold, min_rank, verbose)
        expert_stats = prune_global_experts_by_rank(
            self, max_rank, usage_mode, usage_weight, uniqueness_weight,
            min_experts_per_layer, protect_trainable, verbose)

        if any(module.needs_optim_rebuild for module in self.lora_modules):
            # Preserve Adam history for surviving parameters while dropping removed ones.
            previous_optimizer = self.optimizer
            self._rebuild_optimizer()
            if previous_optimizer is not None and self.optimizer is not None:
                for group in self.optimizer.param_groups:
                    for param in group['params']:
                        if param in previous_optimizer.state:
                            self.optimizer.state[param] = previous_optimizer.state[param]
            for module in self.lora_modules:
                module.needs_optim_rebuild = False
        return {'rank_pruning': rank_stats, 'expert_pruning': expert_stats}

    @torch.no_grad()
    def forward_inference(self, x, *args, **kwargs):
        """Run inference without updating prototype moving averages."""
        self.model.eval() 
        outputs, _ = self.model(x, *args, **kwargs)
        return outputs


@torch.no_grad()
def prune_single_lora_qr_svd(lora_A, lora_B, energy_threshold=0.99, min_rank=1):
    """Compress B @ A through a small QR-SVD core while preserving its energy."""
    if not 0 < energy_threshold <= 1:
        raise ValueError('energy_threshold must be in (0, 1]')
    if not isinstance(min_rank, int) or min_rank < 1:
        raise ValueError('min_rank must be a positive integer')
    A, B = lora_A.weight.detach(), lora_B.weight.detach()
    old_rank = A.shape[0]
    if B.shape[1] != old_rank or lora_A.bias is not None or lora_B.bias is not None:
        raise ValueError('Expected a compatible pair of bias-free LoRA linear layers')

    # QR avoids materializing the large out_dim x in_dim update matrix.
    compute_dtype = torch.float64 if A.dtype == torch.float64 else torch.float32
    Q_B, R_B = torch.linalg.qr(B.to(compute_dtype), mode='reduced')
    Q_A, R_A = torch.linalg.qr(A.T.to(compute_dtype), mode='reduced')
    U, S, Vh = torch.linalg.svd(R_B @ R_A.T, full_matrices=False)
    energy = S.square()
    total_energy = energy.sum()
    if total_energy <= 1e-12:
        new_rank = min(min_rank, len(S))
        retained_energy = 1.0
    else:
        cumulative = energy.cumsum(0) / total_energy
        new_rank = int(torch.searchsorted(cumulative, cumulative.new_tensor(energy_threshold))) + 1
        new_rank = min(max(min_rank, new_rank), len(S))
        retained_energy = float(energy[:new_rank].sum() / total_energy)

    sqrt_S = S[:new_rank].sqrt()
    new_A = nn.Linear(A.shape[1], new_rank, bias=False).to(device=A.device, dtype=A.dtype)
    new_B = nn.Linear(new_rank, B.shape[0], bias=False).to(device=B.device, dtype=B.dtype)
    new_A.weight.copy_((sqrt_S[:, None] * Vh[:new_rank] @ Q_A.T).to(A.dtype))
    new_B.weight.copy_(((Q_B @ U[:, :new_rank]) * sqrt_S).to(B.dtype))
    new_A.weight.requires_grad_(False)
    new_B.weight.requires_grad_(False)
    return new_A, new_B, old_rank, new_rank, retained_energy, S.cpu()


@torch.no_grad()
def prune_all_lora_experts(model, energy_threshold=0.99, min_rank=1, verbose=True):
    """Compress frozen, full-rank experts and preserve active experts and scaling."""
    if not 0 < energy_threshold <= 1 or not isinstance(min_rank, int) or min_rank < 1:
        raise ValueError('Expected energy_threshold in (0, 1] and a positive integer min_rank')
    replacements = []
    for name, module in model.named_modules():
        if not isinstance(module, AutonomousLoRALayer):
            continue
        for i, (A, B) in enumerate(zip(module.lora_A, module.lora_B)):
            if A.weight.requires_grad or B.weight.requires_grad or A.out_features < module.r:
                continue
            result = prune_single_lora_qr_svd(A, B, energy_threshold, min_rank)
            replacements.append((name, module, i, result))

    # Compute all decompositions before replacing any parameters.
    stats = []
    for name, module, i, result in replacements:
        new_A, new_B, old_rank, new_rank, retained_energy, singular_values = result
        if new_rank < old_rank:
            module.lora_A[i], module.lora_B[i] = new_A, new_B
            module.r_orthos[i] = min(module.r_orthos[i], new_rank)
            module.needs_optim_rebuild = True
        stats.append(dict(module=name, expert_idx=i, old_rank=old_rank, new_rank=new_rank,
                          retained_energy=retained_energy, singular_values=singular_values))
        if verbose:
            print(f'RANK PRUNE {name} / expert {i}: {old_rank} -> {new_rank}, energy={retained_energy:.6f}')
    return stats


def _expert_current_rank(module, expert_idx):
    return module.lora_A[expert_idx].out_features


def _expert_usage_frequency(module, expert_idx, mode='omega'):
    lifetime = max(1, module.forward_step - module.expert_birth_step[expert_idx] + 1)
    if mode == 'omega':
        return module.expert_usage_weight_sum[expert_idx] / lifetime
    if mode == 'count':
        return module.expert_usage_count[expert_idx] / lifetime
    raise ValueError("usage mode must be 'omega' or 'count'")


def _expert_domain_uniqueness(module, expert_idx, alive_indices=None):
    """Measure prototype coverage within a layer, using (1 - max cosine) / 2."""
    if alive_indices is None:
        alive_indices = range(len(module.prototypes))
    others = [i for i in alive_indices if i != expert_idx]
    if not others:
        return 1.0
    proto = F.normalize(module.prototypes[expert_idx].detach().float(), dim=0)
    historical = torch.stack([F.normalize(module.prototypes[i].detach().float(), dim=0) for i in others])
    similarity = float((historical @ proto).max())
    return 0.5 * (1.0 - max(-1.0, min(1.0, similarity)))


def _rebuild_expert_pool(module, keep_indices):
    """Keep parameters, routing memories and usage records in the same order."""
    keep_indices = sorted(keep_indices)
    old_count = len(module.lora_A)
    module.lora_A = nn.ModuleList([module.lora_A[i] for i in keep_indices])
    module.lora_B = nn.ModuleList([module.lora_B[i] for i in keep_indices])
    for name in ('prototypes', 'domain_sim_memory', 'r_orthos',
                 'expert_usage_weight_sum', 'expert_usage_count', 'expert_birth_step'):
        values = getattr(module, name)
        setattr(module, name, [values[i] for i in keep_indices])
    if hasattr(module, '_current_sim') and len(module._current_sim) == old_count:
        module._current_sim = module._current_sim[keep_indices]
    module.patience_counter = 0
    module.needs_optim_rebuild = True


@torch.no_grad()
def prune_global_experts_by_rank(model, max_rank, usage_mode='omega', usage_weight=0.5,
                                 uniqueness_weight=0.5, min_experts_per_layer=1,
                                 protect_trainable=True, verbose=True):
    """Remove low-scoring experts until the global rank budget is met, when feasible."""
    if not isinstance(max_rank, int) or max_rank < 0:
        raise ValueError('max_rank must be a nonnegative integer')
    if usage_mode not in ('omega', 'count'):
        raise ValueError("usage_mode must be 'omega' or 'count'")
    if min_experts_per_layer < 1 or not isinstance(min_experts_per_layer, int):
        raise ValueError('min_experts_per_layer must be a positive integer')
    weight_sum = usage_weight + uniqueness_weight
    if not math.isfinite(weight_sum) or min(usage_weight, uniqueness_weight) < 0 or weight_sum <= 0:
        raise ValueError('Importance weights must be finite, nonnegative and have a positive sum')
    wu, wd = usage_weight / weight_sum, uniqueness_weight / weight_sum
    layers = [(name, module) for name, module in model.named_modules()
              if isinstance(module, AutonomousLoRALayer) and len(module.lora_A)]
    alive = {id(module): set(range(len(module.lora_A))) for _, module in layers}
    total_rank_before = sum(_expert_current_rank(module, i)
                            for _, module in layers for i in alive[id(module)])
    total_rank = total_rank_before
    pruned = []
    while total_rank > max_rank:
        candidates = []
        for name, module in layers:
            indices = sorted(alive[id(module)])
            if len(indices) <= min_experts_per_layer:
                continue
            for i in indices:
                if protect_trainable and (module.lora_A[i].weight.requires_grad or module.lora_B[i].weight.requires_grad):
                    continue
                usage = _expert_usage_frequency(module, i, usage_mode)
                uniqueness = _expert_domain_uniqueness(module, i, indices)
                rank = _expert_current_rank(module, i)
                candidates.append(dict(module_name=name, module=module, expert_idx=i, rank=rank,
                                       usage=usage, uniqueness=uniqueness, score=wu * usage + wd * uniqueness))
        if not candidates:
            break
        # Recompute uniqueness after each removal, with the original tie-breaking order.
        victim = min(candidates, key=lambda item: (item['score'], item['usage'], item['uniqueness'], -item['rank']))
        alive[id(victim['module'])].remove(victim['expert_idx'])
        total_rank -= victim['rank']
        record = {key: value for key, value in victim.items() if key != 'module'}
        pruned.append(record)
        if verbose:
            print(f"EXPERT PRUNE {victim['module_name']} / expert {victim['expert_idx']}, remaining rank={total_rank}")

    layer_stats = []
    for name, module in layers:
        before = len(module.lora_A)
        keep = sorted(alive[id(module)])
        if len(keep) < before:
            _rebuild_expert_pool(module, keep)
        layer_stats.append(dict(module_name=name, experts_before=before, experts_after=len(keep),
                                rank_after=sum(_expert_current_rank(module, i) for i in range(len(keep)))))
    if verbose and total_rank > max_rank:
        print('Rank budget cannot be met while protecting active experts and per-layer minima.')
    return dict(usage_mode=usage_mode, max_rank=max_rank, total_rank_before=total_rank_before,
                total_rank_after=total_rank, num_pruned=len(pruned), pruned=pruned,
                layers=layer_stats, budget_satisfied=total_rank <= max_rank)
