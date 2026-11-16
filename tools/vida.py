import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import torch.optim as optim
from copy import deepcopy
from typing import Callable, Dict, List, Optional, Tuple


def update_ema_variables(ema_model, model, alpha_teacher, alpha_vida):#, iteration):
    # for ema_param, param in zip(ema_model.parameters(), model.parameters()):
    #     ema_param.data[:] = alpha_teacher * ema_param[:].data[:] + (1 - alpha_teacher) * param[:].data[:]
    # return ema_model
    for ema_param, (name, param) in zip(ema_model.parameters(), model.named_parameters()):
        #ema_param.data.mul_(alpha).add_(1 - alpha, param.data)
        if "vida_" in name:
            ema_param.data[:] = alpha_vida * ema_param[:].data[:] + (1 - alpha_vida) * param[:].data[:]
        else:
            ema_param.data[:] = alpha_teacher * ema_param[:].data[:] + (1 - alpha_teacher) * param[:].data[:]
    return ema_model


class ViDAInjectedLinear(nn.Module):
    def __init__(self, in_features, out_features, bias=False, r=4, r2 = 64):
        super().__init__()

        self.linear_vida = nn.Linear(in_features, out_features, bias)
        self.vida_down = nn.Linear(in_features, r, bias=False)
        self.vida_up = nn.Linear(r, out_features, bias=False)
        self.vida_down2 = nn.Linear(in_features, r2, bias=False)
        self.vida_up2 = nn.Linear(r2, out_features, bias=False)
        self.scale1 = 1.0
        self.scale2 = 1.0

        nn.init.normal_(self.vida_down.weight, std=1 / r**2)
        nn.init.zeros_(self.vida_up.weight)

        nn.init.normal_(self.vida_down2.weight, std=1 / r2**2)
        nn.init.zeros_(self.vida_up2.weight)

    def forward(self, input):
        return self.linear_vida(input) + self.vida_up(self.vida_down(input)) * self.scale1 + self.vida_up2(self.vida_down2(input)) * self.scale2



def inject_trainable_vida(
    model: nn.Module,
    target_replace_module: List[str] = ["CrossAttention", "Attention"],
    r: int = 4,
    r2: int = 16,
):
    """
    inject vida into model, and returns vida parameter groups.
    """

    require_grad_params = []
    names = []

    for _module in model.modules():
        if _module.__class__.__name__ in target_replace_module:
            for name, _child_module in _module.named_modules():
                if _child_module.__class__.__name__ == "Linear":
                    weight = _child_module.weight
                    bias = _child_module.bias
                    _tmp = ViDAInjectedLinear(
                        _child_module.in_features,
                        _child_module.out_features,
                        _child_module.bias is not None,
                        r,
                        r2,
                    )
                    _tmp.linear_vida.weight = weight
                    if bias is not None:
                        _tmp.linear_vida.bias = bias

                    # switch the module
                    _module._modules[name] = _tmp

                    require_grad_params.extend(
                        list(_module._modules[name].vida_up.parameters())
                    )
                    require_grad_params.extend(
                        list(_module._modules[name].vida_down.parameters())
                    )
                    _module._modules[name].vida_up.weight.requires_grad = True
                    _module._modules[name].vida_down.weight.requires_grad = True

                    require_grad_params.extend(
                        list(_module._modules[name].vida_up2.parameters())
                    )
                    require_grad_params.extend(
                        list(_module._modules[name].vida_down2.parameters())
                    )
                    _module._modules[name].vida_up2.weight.requires_grad = True
                    _module._modules[name].vida_down2.weight.requires_grad = True                    
                    names.append(name)

    return require_grad_params, names


class ViDA(nn.Module):
    """ViDA adapts a model by entropy minimization during testing.

    Once tented, a model adapts itself by updating on every forward.
    """
    def __init__(self, model, optimizer, steps=1, episodic=False, ema=0.99, ema_vida = 0.99, rst_m=0.1, anchor_thr=0.9, unc_thr = 0.2):
        super().__init__()
        self.model = model
        self.optimizer = optimizer
        self.steps = steps
        assert steps > 0, "ViDA requires >= 1 step(s) to forward and update"
        self.episodic = episodic
        
        self.model_state, self.optimizer_state, self.model_ema, self.model_anchor = \
            copy_model_and_optimizer(self.model, self.optimizer)
        # self.transform = get_tta_transforms()    
        self.alpha_teacher = ema
        self.alpha_vida = ema_vida
        self.rst = rst_m
        self.thr = unc_thr

    def reset(self):
        if self.model_state is None or self.optimizer_state is None:
            raise Exception("cannot reset without saved model/optimizer state")
        load_model_and_optimizer(self.model, self.optimizer,
                                 self.model_state, self.optimizer_state)
        # Use this line to also restore the teacher model                         
        self.model_state, self.optimizer_state, self.model_ema, self.model_anchor = \
            copy_model_and_optimizer(self.model, self.optimizer)

    def set_scale(self, update_model, high, low):
        for name, module in update_model.named_modules():
            if hasattr(module, 'scale1'):
                module.scale1 = low.item()
            elif hasattr(module, 'scale2'):
                module.scale2 = high.item()
        # print('2')
    @torch.enable_grad()  # ensure grads in possible no grad context for testing
    def forward_and_adapt(self, x, label):
        self.model_ema.eval()
        # Teacher Prediction
        # anchor_prob = torch.nn.functional.softmax(self.model_anchor(x), dim=1).max(1)[0]
        # Augmentation-averaged Prediction
        N = 10 
        outputs_uncs = []
        # for i in range(N):
        # outputs, _  = self.model_ema(x).detach()
            # outputs_uncs.append(outputs_)
        # outputs_unc = torch.stack(outputs_uncs)
        # variance = torch.var(outputs_unc, dim=0)
        # uncertainty = torch.mean(variance) * 0.1
        # if uncertainty>= self.thr:
        #     lambda_high = 1+uncertainty
        #     lambda_low = 1-uncertainty
        # else:
        #     lambda_low = 1+uncertainty
        #     lambda_high = 1-uncertainty
        # self.set_scale(update_model = model, high = lambda_high, low = lambda_low)
        # self.set_scale(update_model = self.model_ema, high = lambda_high, low = lambda_low)
        standard_ema, _ = self.model_ema(x)
        outputs, _ = self.model(x)
        # Student update
        loss = (softmax_entropy(outputs, standard_ema.detach())).mean(0) 
        loss.backward()
        self.optimizer.step()
        self.optimizer.zero_grad()
        # Teacher update
        self.model_ema = update_ema_variables(ema_model = self.model_ema, model = self.model, alpha_teacher= self.alpha_teacher, alpha_vida = self.alpha_vida)
        # Stochastic restore
        if True:
            for npp, p in self.model.named_parameters():
                if p.requires_grad:
                    mask = (torch.rand(p.shape)<self.rst).float().cuda() 
                    with torch.no_grad():
                        p.data = self.model_state[npp] * mask + p * (1.-mask)

            # for nm, m  in self.model.named_modules():
            #     for npp, p in m.named_parameters():
            #         if npp in ['weight', 'bias'] and p.requires_grad:
            #             mask = (torch.rand(p.shape)<self.rst).float().cuda() 
            #             with torch.no_grad():
            #                 p.data = self.model_state[f"{nm}.{npp}"] * mask + p * (1.-mask)
        return standard_ema, loss.item()

    @torch.no_grad()
    def forward_inference(self, x, *args, **kwargs):
        """Run inference without updating prototype moving averages."""
        self.model_ema.eval() 
        standard_ema, _ = self.model_ema(x)        
        return standard_ema


@torch.jit.script
def softmax_entropy(x, x_ema):# -> torch.Tensor:
    """Entropy of softmax distribution from logits."""
    return -(x_ema.softmax(1) * x.log_softmax(1)).sum(1)

def collect_params(model):
    """Collect all trainable parameters.

    Walk the model's modules and collect all parameters.
    Return the parameters and their names.

    Note: other choices of parameterization are possible!
    """
    vida_params_list = []
    model_params_lst = []
    for name, param in model.named_parameters():
        if 'vida_' in name:
            vida_params_list.append(param)
        else:
            model_params_lst.append(param)     
    return model_params_lst, vida_params_list


def copy_model_and_optimizer(model, optimizer):
    """Copy the model and optimizer states for resetting after adaptation."""
    model_state = deepcopy(model.state_dict())
    model_anchor = deepcopy(model)
    optimizer_state = deepcopy(optimizer.state_dict())
    ema_model = deepcopy(model)
    for param in ema_model.parameters():
        param.detach_()
    return model_state, optimizer_state, ema_model, model_anchor


def load_model_and_optimizer(model, optimizer, model_state, optimizer_state):
    """Restore the model and optimizer states from copies."""
    model.load_state_dict(model_state, strict=True)
    optimizer.load_state_dict(optimizer_state)


def configure_model(model):
    """Configure model for use with tent."""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = model.cpu()
    vida_params, vida_names = inject_trainable_vida(model = model, target_replace_module = ['Mlp'], \
            r = 1, r2 = 128)

    # if cfg.TEST.ckpt!=None:
    #     checkpoint = torch.load(cfg.TEST.ckpt)
    #     model.load_state_dict(checkpoint, strict=True)
    model.to(device)
    model.train()
    return model


def setup_vida(model):
    model = configure_model(model)
    model_param, vida_param = collect_params(model)
    optimizer = setup_optimizer_vida(model_param, vida_param, 1e-4, 1e-4)
    vida_model = ViDA(model, optimizer,
                           steps=1,
                           ema = 0.999,
                           ema_vida = 0.999,
                           )

    return vida_model

def setup_optimizer_vida(params, params_vida, model_lr, vida_lr):
    return optim.Adam([{"params": params, "lr": model_lr},
                                  {"params": params_vida, "lr": vida_lr}],
                                 lr=1e-5, betas=(0.9, 0.999),weight_decay=0.)

