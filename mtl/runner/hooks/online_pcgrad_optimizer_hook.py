import torch

from mmcv.runner import OptimizerHook
from mmcv.runner.hooks import HOOKS

try:
    # mmcv 1.x
    from mmcv.runner import wrap_fp16_model
except Exception:
    wrap_fp16_model = None


@HOOKS.register_module()
class OnlinePCGradOptimizerHook(OptimizerHook):
    """Online PCGrad with EMA gradient memory for one-task-per-iter MTL.
    + Optional AMP (GradScaler) for speed/memory on single GPU.
    """

    def __init__(
        self,
        shared_param_prefixes=("backbone", "neck", "shared_encoder"),
        grad_mem_ema=0.9,
        warmup_iters=1000,
        eps=1e-12,
        # AMP
        use_amp=False,
        amp_init_scale=65536.0,
        amp_growth_interval=2000,
        **kwargs
    ):
        super().__init__(**kwargs)
        self.shared_param_prefixes = tuple(shared_param_prefixes)
        self.grad_mem_ema = float(grad_mem_ema)
        self.warmup_iters = int(warmup_iters)
        self.eps = float(eps)

        self.use_amp = bool(use_amp)
        self.amp_init_scale = float(amp_init_scale)
        self.amp_growth_interval = int(amp_growth_interval)
        self.scaler = None

        self._iter = 0
        self._param_slices = None  # list[(param, start, end)]
        self._total_numel = 0
        self._grad_memory = {}  # task -> flat grad tensor (fp32)
        self._flat_buf = None   # reuse buffer to avoid alloc every iter

    def before_run(self, runner):
        # enable fp16 casting path used by mmcv's auto_fp16 decorators (your model.forward has @auto_fp16)
        if self.use_amp and wrap_fp16_model is not None:
            wrap_fp16_model(runner.model)

        if self.use_amp and torch.cuda.is_available():
            self.scaler = torch.cuda.amp.GradScaler(
                init_scale=self.amp_init_scale,
                growth_interval=self.amp_growth_interval,
                enabled=True
            )
        else:
            self.scaler = None

    def _build_param_slices(self, model):
        slices = []
        offset = 0
        for name, p in model.named_parameters():
            if (not p.requires_grad) or (p is None):
                continue
            if any(name.startswith(pref) for pref in self.shared_param_prefixes):
                n = p.numel()
                slices.append((p, offset, offset + n))
                offset += n
        self._param_slices = slices
        self._total_numel = offset

    def _flatten_grads(self, device):
        # reuse buffer
        if (self._flat_buf is None) or (self._flat_buf.numel() != self._total_numel) or (self._flat_buf.device != device):
            self._flat_buf = torch.zeros(self._total_numel, device=device, dtype=torch.float32)
        else:
            self._flat_buf.zero_()

        g = self._flat_buf
        for p, s, e in self._param_slices:
            if p.grad is None:
                continue
            gg = p.grad.detach().reshape(-1)
            if gg.dtype != torch.float32:
                gg = gg.float()
            g[s:e] = gg
        return g

    def _write_back_grads(self, flat_grad):
        for p, s, e in self._param_slices:
            if p.grad is None:
                continue
            p.grad.copy_(flat_grad[s:e].view_as(p.grad).to(dtype=p.grad.dtype))

    @torch.no_grad()
    def _pcgrad_project(self, task, g):
        if task is None or self._iter < self.warmup_iters or len(self._grad_memory) == 0:
            return g

        g_new = g
        for other_task, g_mem in self._grad_memory.items():
            if other_task == task:
                continue
            denom = g_mem.pow(2).sum().clamp_min(self.eps)
            dot = torch.dot(g_new, g_mem)
            if dot < 0:
                g_new = g_new - (dot / denom) * g_mem
        return g_new

    @torch.no_grad()
    def _update_memory(self, task, g):
        if task is None:
            return
        if task not in self._grad_memory:
            self._grad_memory[task] = g.detach().clone()
        else:
            self._grad_memory[task].mul_(self.grad_mem_ema).add_(g, alpha=1.0 - self.grad_mem_ema)

    def after_train_iter(self, runner):
        self._iter += 1

        # 1) backward
        try:
            runner.optimizer.zero_grad(set_to_none=True)
        except TypeError:
            runner.optimizer.zero_grad()

        loss = runner.outputs['loss']

        if self.use_amp and self.scaler is not None:
            self.scaler.scale(loss).backward()
            # unscale before pcgrad + clip
            self.scaler.unscale_(runner.optimizer)
        else:
            loss.backward()

        # 2) pcgrad on shared params
        model = runner.model.module if hasattr(runner.model, 'module') else runner.model
        task = runner.outputs.get('task', None)

        if self._param_slices is None:
            self._build_param_slices(model)

        if self._total_numel > 0:
            device = next(model.parameters()).device
            g = self._flatten_grads(device=device)
            g_proj = self._pcgrad_project(task, g)
            self._write_back_grads(g_proj)
            self._update_memory(task, g_proj)

        # 3) clip + step
        if self.grad_clip is not None:
            self.clip_grads(model.parameters())

        if self.use_amp and self.scaler is not None:
            self.scaler.step(runner.optimizer)
            self.scaler.update()
        else:
            runner.optimizer.step()
