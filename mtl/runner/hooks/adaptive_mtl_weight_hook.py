from mmcv.runner.hooks import HOOKS, Hook
import numpy as np
from collections import deque


@HOOKS.register_module()
class AdaptiveMTLWeightHook(Hook):
    """
    Robust version:
      - Deep search to find MultiDataLoader-like object that owns:
          dataset_list + iteration_strategy(with set_p)
      - Cache found (mdl, strat, ds_list, ds_task_map) to avoid early None.
      - Always prints non-empty locate debug.
      - Sampling update starts immediately once strategy found (no silent None).
    """

    def __init__(self,
                 ema=0.9,
                 update_interval=200,

                 # task_weight update
                 update_task_weight=True,
                 weight_mode='progress',     # 'progress' recommended
                 gamma_weight=4.0,
                 w_min=0.2,
                 w_max=5.0,

                 # sampling update
                 update_sampling_p=True,
                 warmup_iters=0,             # set 0 -> start as soon as strategy is found
                 progress_gamma=6.0,
                 p_mix=0.35,
                 p_ema=0.5,

                 # task uncertainty weighting (Kendall CVPR'18)
                 # If True: model will use uncertainty weighting and task_weight will be disabled.
                 uncertainty_weight=False,
                 uncertainty_init=0.0,

                 # floors
                 p_min=0.15,
                 p_min_map=None,             # e.g. dict(seg=0.25)

                 # log/debug
                 freq_window=2000,
                 debug=True):
        self.ema = float(ema)
        self.update_interval = int(update_interval)

        self.update_task_weight = bool(update_task_weight)
        self.weight_mode = str(weight_mode)
        self.gamma_weight = float(gamma_weight)
        self.w_min = float(w_min)
        self.w_max = float(w_max)

        self.update_sampling_p = bool(update_sampling_p)
        self.warmup_iters = int(warmup_iters)
        self.progress_gamma = float(progress_gamma)
        self.p_mix = float(p_mix)
        self.p_ema = float(p_ema)

        self.uncertainty_weight = bool(uncertainty_weight)
        self.uncertainty_init = float(uncertainty_init)

        self.p_min = float(p_min)
        self.p_min_map = dict(p_min_map) if isinstance(p_min_map, dict) else None

        self.freq_window = int(freq_window)
        self.debug = bool(debug)

        self.loss_ema = {}
        self.loss_ema_prev = {}
        self.task_hist = deque(maxlen=self.freq_window)

        # cache for strategy
        self._cache_valid = False
        self._cache_mdl = None
        self._cache_strat = None
        self._cache_ds_list = None
        self._cache_ds_task_map = None
        self._cache_locate_dbg = None

        self._printed_debug = False

    # -----------------------------
    # one-time setup (link hook switches -> model switches)
    # -----------------------------
    def before_run(self, runner):
        """Make the control logic *config-driven* from custom_hooks.

        You can control behavior solely via custom_hooks params:
          - update_task_weight: dynamic task_weight (and also whether model applies task_weight)
          - update_sampling_p:  dynamic sampling probability
          - uncertainty_weight: Kendall uncertainty weighting (disables task_weight)

        This keeps the config usage clean and explicit.
        """
        model = runner.model.module if hasattr(runner.model, "module") else runner.model

        # uncertainty weighting takes precedence
        if self.uncertainty_weight:
            if self.update_task_weight:
                runner.logger.warning(
                    "[AdaptiveMTL] uncertainty_weight=True -> disable update_task_weight to avoid double weighting."
                )
                self.update_task_weight = False

            if hasattr(model, "use_uncertainty_weight"):
                model.use_uncertainty_weight = True
            if hasattr(model, "use_task_weight"):
                model.use_task_weight = False

            # init log_vars if present
            if hasattr(model, "task_log_vars") and model.task_log_vars is not None:
                try:
                    model.task_log_vars.data.fill_(self.uncertainty_init)
                except Exception:
                    pass

            runner.logger.info(
                f"[AdaptiveMTL] Mode=uncertainty_weight (init={self.uncertainty_init}); "
                f"update_sampling_p={self.update_sampling_p}; update_task_weight={self.update_task_weight}"
            )

        else:
            # task_weight mode: model applies task_weight iff update_task_weight=True
            if hasattr(model, "use_uncertainty_weight"):
                model.use_uncertainty_weight = False
            if hasattr(model, "use_task_weight"):
                model.use_task_weight = bool(self.update_task_weight)

            runner.logger.info(
                f"[AdaptiveMTL] Mode=task_weight (apply/update={self.update_task_weight}); "
                f"update_sampling_p={self.update_sampling_p}"
            )

    # -----------------------------
    # loss parsing
    # -----------------------------
    def _get_total_loss_from_outputs(self, outputs):
        raw_log_vars = outputs.get("raw_log_vars", None)
        if raw_log_vars is None:
            return None
        for k, v in raw_log_vars.items():
            if k.endswith(".loss"):
                try:
                    return float(v)
                except Exception:
                    return None
        return None

    def _recent_freq(self):
        if len(self.task_hist) == 0:
            return {}
        cnt = {}
        for t in self.task_hist:
            cnt[t] = cnt.get(t, 0) + 1
        total = float(len(self.task_hist))
        return {k: v / total for k, v in cnt.items()}

    # -----------------------------
    # probability projection with strict floors
    # -----------------------------
    def _project_with_lower_bounds(self, p, lower):
        p = np.asarray(p, dtype=np.float64)
        lower = np.asarray(lower, dtype=np.float64)
        n = p.shape[0]
        if n == 0:
            return []

        lower = np.clip(lower, 0.0, 1.0)
        s_lower = float(np.sum(lower))
        if s_lower >= 1.0:
            lower = lower / max(s_lower, 1e-12)
            return lower.tolist()

        p = np.maximum(p, 0.0)
        p_shift = np.maximum(p - lower, 0.0)
        rem = 1.0 - s_lower
        z = float(np.sum(p_shift))

        if z <= 1e-12:
            out = lower + rem / n
        else:
            out = lower + (p_shift / z) * rem

        out = np.maximum(out, lower)
        out = out / max(float(np.sum(out)), 1e-12)
        out = np.maximum(out, lower)
        out = out / max(float(np.sum(out)), 1e-12)
        return out.tolist()

    # -----------------------------
    # Deep locator (key fix)
    # -----------------------------
    def _is_strategy_holder(self, obj):
        """Check if obj looks like MultiDataLoader with iteration_strategy."""
        if obj is None:
            return False
        if hasattr(obj, "dataset_list") and hasattr(obj, "iteration_strategy"):
            strat = getattr(obj, "iteration_strategy", None)
            if strat is not None and hasattr(strat, "set_p"):
                ds_list = getattr(obj, "dataset_list", None)
                if ds_list is not None and len(list(ds_list)) > 0:
                    return True
        return False

    def _deep_iter_children(self, obj):
        """Yield possible children objects to traverse."""
        if obj is None:
            return
        # common wrapper attributes
        for attr in ("_dataloader", "dataloader", "_data_loader", "data_loader",
                     "_inner_loader", "_loader", "loader", "inner_loader"):
            if hasattr(obj, attr):
                try:
                    child = getattr(obj, attr)
                    if child is not None and child is not obj:
                        yield (attr, child)
                except Exception:
                    pass

        # containers
        if isinstance(obj, dict):
            for k, v in obj.items():
                yield (f"dict[{k}]", v)
        elif isinstance(obj, (list, tuple)):
            for i, v in enumerate(obj):
                yield (f"list[{i}]", v)

        # generic __dict__ scan (best-effort)
        try:
            d = getattr(obj, "__dict__", None)
            if isinstance(d, dict):
                for k, v in d.items():
                    if k.startswith("__"):
                        continue
                    # skip trivial types
                    if isinstance(v, (int, float, str, bool, bytes)):
                        continue
                    yield (f"__dict__.{k}", v)
        except Exception:
            pass

    def _locate_strategy_deep(self, runner):
        """
        Find the first object in runner.data_loader graph that holds
        dataset_list + iteration_strategy(with set_p).
        """
        root = getattr(runner, "data_loader", None)
        if isinstance(root, (list, tuple)) and len(root) > 0:
            root = root[0]

        # BFS traversal with visited
        queue = [("runner.data_loader", root)]
        visited = set()

        def _id(x):
            return id(x)

        while queue:
            path, obj = queue.pop(0)
            if obj is None:
                continue
            oid = _id(obj)
            if oid in visited:
                continue
            visited.add(oid)

            if self._is_strategy_holder(obj):
                mdl = obj
                strat = getattr(mdl, "iteration_strategy")
                ds_list = list(getattr(mdl, "dataset_list"))
                ds_task_map = {}
                # try to infer dataset->task mapping
                for ds in ds_list:
                    t = None
                    try:
                        # common: mdl.loaders[ds].dataset.task
                        t = getattr(mdl.loaders[ds].dataset, "task", None)
                    except Exception:
                        t = None
                    ds_task_map[ds] = t
                locate_dbg = (f"found_path={path} holder={type(mdl).__name__} "
                              f"strat={type(strat).__name__} strat_module={getattr(type(strat),'__module__','?')} "
                              f"dataset_list={ds_list}")
                return mdl, strat, ds_list, ds_task_map, locate_dbg

            # expand children
            for edge, child in self._deep_iter_children(obj):
                queue.append((f"{path}->{edge}:{type(child).__name__}", child))

        # not found
        return None, None, None, None, f"not_found (root={type(root).__name__})"

    def _ensure_cache(self, runner):
        """
        Ensure we have a valid cached strategy. If cache invalid, deep-search again.
        """
        # quick validate cache
        if self._cache_valid and self._cache_mdl is not None and self._cache_strat is not None:
            try:
                if self._is_strategy_holder(self._cache_mdl):
                    return True
            except Exception:
                pass
            self._cache_valid = False

        mdl, strat, ds_list, ds_task_map, locate_dbg = self._locate_strategy_deep(runner)
        self._cache_mdl = mdl
        self._cache_strat = strat
        self._cache_ds_list = ds_list
        self._cache_ds_task_map = ds_task_map
        self._cache_locate_dbg = locate_dbg
        self._cache_valid = (mdl is not None and strat is not None and ds_list is not None)
        return self._cache_valid

    # -----------------------------
    # main
    # -----------------------------
    def after_train_iter(self, runner):
        outputs = runner.outputs
        task = outputs.get("task", None)
        if task is None:
            return

        total_loss = self._get_total_loss_from_outputs(outputs)
        if total_loss is None:
            return

        self.task_hist.append(task)

        # EMA update
        if task not in self.loss_ema:
            self.loss_ema[task] = float(total_loss)
        else:
            self.loss_ema[task] = self.ema * self.loss_ema[task] + (1.0 - self.ema) * float(total_loss)

        # interval
        if (runner.iter + 1) % self.update_interval != 0:
            return

        tasks = sorted(self.loss_ema.keys())
        ema_losses = np.array([self.loss_ema[t] for t in tasks], dtype=np.float64)

        # progress ratio
        prog = []
        for t in tasks:
            prev = self.loss_ema_prev.get(t, None)
            if prev is None or prev <= 0:
                prog.append(1.0)
            else:
                prog.append(float(self.loss_ema[t]) / max(float(prev), 1e-12))
        prog = np.array(prog, dtype=np.float64)
        prog = np.clip(prog, 0.5, 1.5)

        # update task_weight
        model = runner.model.module if hasattr(runner.model, "module") else runner.model
        weights = None
        if self.update_task_weight and hasattr(model, "task_weight") and isinstance(model.task_weight, dict):
            if self.weight_mode == "progress":
                w = prog ** self.gamma_weight
                w = w / max(float(np.mean(w)), 1e-12)
            else:
                w = np.ones_like(prog)
            w = np.clip(w, self.w_min, self.w_max)
            weights = w
            for t, wv in zip(tasks, w.tolist()):
                if t in model.task_weight:
                    model.task_weight[t] = float(wv)

        # ensure strategy cache (deep search)
        found = self._ensure_cache(runner)
        locate_dbg = self._cache_locate_dbg if self._cache_locate_dbg is not None else "locate_dbg=None"

        if self.debug and (not self._printed_debug):
            self._printed_debug = True
            runner.logger.info(
                f"[AdaptiveMTL][DEBUG] runner.data_loader type={type(getattr(runner,'data_loader',None))} locate={locate_dbg}"
            )

        p_set = None
        p_now = None

        if self.update_sampling_p and found:
            strat = self._cache_strat
            ds_list = self._cache_ds_list
            ds_task_map = self._cache_ds_task_map

            # warmup: still update with uniform (so never None once strat found)
            if (runner.iter + 1) <= self.warmup_iters:
                p_task = np.ones(len(tasks), dtype=np.float64) / float(len(tasks))
            else:
                score = (prog ** self.progress_gamma).astype(np.float64)
                score = np.maximum(score, 1e-12)
                p_task = score / float(np.sum(score))
                # mix with uniform
                uniform = np.ones_like(p_task) / float(len(p_task))
                p_task = (1.0 - self.p_mix) * p_task + self.p_mix * uniform

            p_task_map = {t: float(p) for t, p in zip(tasks, p_task.tolist())}

            # dataset order + floors
            p_ds_raw = []
            lower = []
            for ds in ds_list:
                ds_task = ds_task_map.get(ds, None)
                p_ds_raw.append(p_task_map.get(ds_task, 1.0))
                if self.p_min_map is not None and ds_task in self.p_min_map:
                    lower.append(float(self.p_min_map[ds_task]))
                else:
                    lower.append(float(self.p_min))

            p_ds = self._project_with_lower_bounds(p_ds_raw, lower)

            # smooth with existing
            try:
                p_old = np.array(list(getattr(strat, "p")), dtype=np.float64)
                if p_old.shape[0] == len(p_ds):
                    p_new = (1.0 - self.p_ema) * p_old + self.p_ema * np.array(p_ds, dtype=np.float64)
                    p_ds = self._project_with_lower_bounds(p_new.tolist(), lower)
            except Exception:
                pass

            try:
                strat.set_p(p_ds)
                p_set = p_ds
            except Exception:
                p_set = None

            try:
                p_now = [float(x) for x in list(getattr(strat, "p"))]
            except Exception:
                p_now = None

        # snapshot prev
        self.loss_ema_prev = {k: float(v) for k, v in self.loss_ema.items()}

        if self.debug:
            recent_freq = self._recent_freq()
            w_list = [round(float(x), 6) for x in (weights.tolist() if weights is not None else [1.0]*len(tasks))]
            runner.logger.info(
                f"[AdaptiveMTL] iter={runner.iter+1} tasks={tasks} "
                f"loss_ema={[round(float(x), 6) for x in ema_losses.tolist()]} "
                f"prog={[round(float(x), 6) for x in prog.tolist()]} "
                f"weights={w_list} task_weight={getattr(model,'task_weight',None)} "
                f"p_set={p_set} p_now={p_now} recent_freq={recent_freq} (window={len(self.task_hist)})"
            )
