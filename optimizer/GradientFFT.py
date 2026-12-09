

import torch
import torch.nn as nn
import torch.nn.functional as F


class GradientFFTFilter(torch.optim.Optimizer):
    def __init__(
        self,
        params,
        base_optimizer,
        args,        
        max_grad_norm=1.0,
        current_round = 0
    ):
        self.args = args
        defaults = dict(filter_ratio=self.args.filter_ratio)
        super().__init__(params, defaults)

        self.base_optimizer = base_optimizer
        self.param_groups = self.base_optimizer.param_groups

        self.filter_ratio = self.args.filter_ratio
        self.filter_type = self.args.filter_type
        self.suppression_mode = self.args.suppression_mode
        self.filter_scope = getattr(self.args, 'filter_scope', 'all')
        self.filter_scopes = self._parse_filter_scopes(self.filter_scope)
        self.max_grad_norm = max_grad_norm
        self.param_to_name = {}
        self.param_to_is_conv = {}
        self.param_to_is_norm = {}

    @staticmethod
    def _parse_filter_scopes(filter_scope):
        aliases = {
            'class_head': 'classifier',
            'classification_head': 'classifier',
            'head': 'classifier',
            'fc': 'classifier',
            'patch': 'patch_embed',
            'patch_embedding': 'patch_embed',
            'stem': 'patch_embed',
            'attention': 'attn',
            'self_attention': 'attn',
            'ffn': 'mlp',
            'feedforward': 'mlp',
            'feed_forward': 'mlp',
            'early': 'shallow',
            'mid': 'middle',
            'late': 'deep',
            'conv_only': 'conv',
            'convolution': 'conv',
            'convolutional': 'conv',
        }
        valid_scopes = {
            'all',
            'classifier',
            'patch_embed',
            'attn',
            'mlp',
            'shallow',
            'middle',
            'deep',
            'conv',
            'none',
        }
        raw_scopes = str(filter_scope).replace('+', ',').split(',')
        scopes = {aliases.get(scope.strip().lower(), scope.strip().lower()) for scope in raw_scopes if scope.strip()}
        scopes = scopes or {'all'}
        unknown_scopes = scopes - valid_scopes

        if unknown_scopes:
            raise ValueError(
                f"Unknown filter_scope(s): {sorted(unknown_scopes)}. "
                f"Valid scopes are: {sorted(valid_scopes)}"
            )
        return scopes

    def set_param_names(self, model):
        modules = dict(model.named_modules())
        conv_types = (
            nn.Conv1d,
            nn.Conv2d,
            nn.Conv3d,
            nn.ConvTranspose1d,
            nn.ConvTranspose2d,
            nn.ConvTranspose3d,
        )

        self.param_to_name = {}
        self.param_to_is_conv = {}
        self.param_to_is_norm = {}

        for name, p in model.named_parameters():
            module_name = name.rsplit('.', 1)[0] if '.' in name else ''
            module = modules.get(module_name, None)
            self.param_to_name[id(p)] = name
            self.param_to_is_conv[id(p)] = isinstance(module, conv_types)
            self.param_to_is_norm[id(p)] = isinstance(
                module,
                (
                    nn.BatchNorm1d,
                    nn.BatchNorm2d,
                    nn.BatchNorm3d,
                    nn.GroupNorm,
                    nn.LayerNorm,
                    nn.InstanceNorm1d,
                    nn.InstanceNorm2d,
                    nn.InstanceNorm3d,
                ),
            )

    def _has_path_token(self, name, token):
        return f'.{token}.' in f'.{name}.'

    def _is_filterable_parameter(self, name, param_id):
        if name is None:
            return False

        name = name.lower()
        return (
            not self.param_to_is_norm.get(param_id, False) and
            'weight' in name and
            'bn' not in name and
            'bias' not in name and
            'gn' not in name and
            'norm' not in name
        )

    def _is_downsample_parameter(self, name):
        return name is not None and 'downsample' in name.lower()

    def _is_classifier_parameter(self, name, param_id):
        name = name.lower()
        classifier_tokens = {'linear', 'fc', 'classifier', 'head', 'out'}
        return any(self._has_path_token(name, token) for token in classifier_tokens)

    def _is_conv_parameter(self, name, param_id):
        if self.param_to_is_conv.get(param_id, False):
            return True

        name = name.lower()
        return 'conv' in name

    def _is_patch_embed_parameter(self, name):
        return self._has_path_token(name.lower(), 'patch_embed')

    def _is_attention_parameter(self, name):
        return self._has_path_token(name.lower(), 'attn')

    def _is_mlp_parameter(self, name):
        return self._has_path_token(name.lower(), 'mlp')

    def _is_stem_parameter(self, name):
        name = name.lower()
        return (
            self._has_path_token(name, 'conv1') and
            not any(self._has_path_token(name, layer) for layer in ('layer1', 'layer2', 'layer3', 'layer4'))
        )

    def is_valid_layer(self, name, param_id=None):
        param_id = param_id if param_id is not None else -1

        if not self._is_filterable_parameter(name, param_id):
            return False

        name = name.lower()

        if 'none' in self.filter_scopes:
            return False

        if 'all' in self.filter_scopes and not self._is_downsample_parameter(name):
            return True

        return (
            ('classifier' in self.filter_scopes and self._is_classifier_parameter(name, param_id)) or
            ('patch_embed' in self.filter_scopes and self._is_patch_embed_parameter(name)) or
            ('attn' in self.filter_scopes and self._is_attention_parameter(name)) or
            ('mlp' in self.filter_scopes and self._is_mlp_parameter(name)) or
            ('shallow' in self.filter_scopes and (self._is_stem_parameter(name) or self._has_path_token(name, 'layer1'))) or
            ('middle' in self.filter_scopes and self._has_path_token(name, 'layer2')) or
            ('deep' in self.filter_scopes and (
                self._has_path_token(name, 'layer3') or
                self._has_path_token(name, 'layer4')
            )) or
            ('conv' in self.filter_scopes and self._is_conv_parameter(name, param_id))
        )



    @torch.no_grad()
    def _fft_filter(self, grad):
        original_shape = grad.shape

        if self.filter_type == 'fft':
            grad_flat = grad.view(-1)


            fft_result = torch.fft.rfft(grad_flat)
            cutoff = int(self.filter_ratio * fft_result.shape[0])

            if cutoff <= 0:
                return grad

            if self.suppression_mode == 'low':
                fft_result[:cutoff] = 0
            elif self.suppression_mode == 'high':
                fft_result[-cutoff:] = 0

            grad_filtered = torch.fft.irfft(fft_result, n=grad_flat.shape[0])
            return grad_filtered.view(original_shape)
                

    def gaussian_kernel_1d(SELF, K, sigma, device=None, dtype=None):
        assert K % 2 == 1, "K must be odd"

        x = torch.arange(K, device=device, dtype=dtype) - (K // 2)
        kernel = torch.exp(-0.5 * (x / sigma) ** 2)
        kernel = kernel / kernel.sum()
        return kernel
    
    def gaussian_detrend(self, g, K=101, sigma=20.0):
        device, dtype = g.device, g.dtype

        kernel = self.gaussian_kernel_1d(K, sigma, device, dtype)
        kernel = kernel.view(1, 1, -1)

        g_ = g.view(1, 1, -1)
        trend = F.conv1d(
            g_,
            kernel,
            padding=K // 2
        ).view_as(g)

        return g - trend

    @torch.no_grad()
    def _norm_projection(self, grad):
        grad_norm = torch.norm(grad)

        if grad_norm > self.max_grad_norm:
            grad = grad * (self.max_grad_norm / (grad_norm + 1e-6))

        return grad

    @torch.no_grad()
    def filter_gradients(self):
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    continue
                
                param_id = id(p)
                name = self.param_to_name.get(param_id, None)
                
                grad = p.grad
                
                if self.is_valid_layer(name, param_id):
                    if self.filter_type == 'fft':
                        grad = self._fft_filter(grad)


                    if self.filter_type == 'norm':
                        grad = self._norm_projection(grad)
                        
                    if self.filter_type == 'pool':
                        trend = F.avg_pool1d(
                                grad.view(1,1,-1),
                                kernel_size=3,
                                stride=1,
                                padding=3//2
                            ).view_as(grad)
                        grad = grad - trend


                    if self.filter_type == 'gaussian':
                        grad = self.gaussian_detrend(grad)


                p.grad.copy_(grad)

    def step(self, closure=None):
        self.filter_gradients()
        return self.base_optimizer.step(closure)

    def zero_grad(self, set_to_none=False):
        self.base_optimizer.zero_grad(set_to_none=set_to_none)

    def state_dict(self):
        return self.base_optimizer.state_dict()

    def load_state_dict(self, state_dict):
        self.base_optimizer.load_state_dict(state_dict)
