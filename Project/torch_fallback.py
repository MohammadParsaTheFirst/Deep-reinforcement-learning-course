#!/usr/bin/env python3
"""
Lightweight pure-NumPy reverse-mode autograd fallback for environments where
PyTorch (`torch`) is not installed. When `torch` is installed, real PyTorch
is always used; this module is only loaded if `import torch` raises
ModuleNotFoundError.
"""

from typing import Any, Callable, Iterable, List, Optional, Tuple, Union
import numpy as np


def device(name: str = "cpu") -> str:
    return "cpu"


class cuda:
    @staticmethod
    def is_available() -> bool:
        return False


def manual_seed(seed: int) -> None:
    np.random.seed(seed)


class no_grad:
    def __enter__(self) -> None:
        pass

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        pass


class Tensor:
    def __init__(
        self,
        data: Any,
        requires_grad: bool = False,
        _children: Tuple["Tensor", ...] = (),
        _backward: Optional[Callable[[], None]] = None,
    ):
        self.data = np.asarray(data, dtype=np.float64)
        self.requires_grad = requires_grad
        self.grad = np.zeros_like(self.data, dtype=np.float64)
        self._children = _children
        self._backward = _backward

    @property
    def shape(self) -> Tuple[int, ...]:
        return self.data.shape

    def detach(self) -> "Tensor":
        return Tensor(self.data.copy(), requires_grad=False)

    def cpu(self) -> "Tensor":
        return self

    def numpy(self) -> np.ndarray:
        return self.data

    def item(self) -> float:
        return float(self.data.item())

    def to(self, dev: Any) -> "Tensor":
        return self

    def __getitem__(self, idx: Any) -> "Tensor":
        out = Tensor(self.data[idx], requires_grad=self.requires_grad, _children=(self,))

        def _bw() -> None:
            if self.requires_grad:
                np.add.at(self.grad, idx, out.grad)

        out._backward = _bw
        return out

    def unsqueeze(self, dim: int) -> "Tensor":
        out = Tensor(np.expand_dims(self.data, axis=dim), requires_grad=self.requires_grad, _children=(self,))

        def _bw() -> None:
            if self.requires_grad:
                self.grad += np.squeeze(out.grad, axis=dim)

        out._backward = _bw
        return out

    def squeeze(self, dim: Optional[int] = None) -> "Tensor":
        orig_shape = self.data.shape
        squeezed = np.squeeze(self.data, axis=dim) if dim is not None else np.squeeze(self.data)
        out = Tensor(squeezed, requires_grad=self.requires_grad, _children=(self,))

        def _bw() -> None:
            if self.requires_grad:
                self.grad += out.grad.reshape(orig_shape)

        out._backward = _bw
        return out

    def reshape(self, *shape: int) -> "Tensor":
        orig_shape = self.data.shape
        out = Tensor(self.data.reshape(*shape), requires_grad=self.requires_grad, _children=(self,))

        def _bw() -> None:
            if self.requires_grad:
                self.grad += out.grad.reshape(orig_shape)

        out._backward = _bw
        return out

    @staticmethod
    def _unbroadcast(grad: np.ndarray, target_shape: Tuple[int, ...]) -> np.ndarray:
        while grad.ndim > len(target_shape):
            grad = grad.sum(axis=0)
        for i, (g_dim, t_dim) in enumerate(zip(grad.shape, target_shape)):
            if t_dim == 1 and g_dim > 1:
                grad = grad.sum(axis=i, keepdims=True)
        return grad

    def __add__(self, other: Any) -> "Tensor":
        other_t = other if isinstance(other, Tensor) else Tensor(other)
        out = Tensor(self.data + other_t.data, requires_grad=self.requires_grad or other_t.requires_grad, _children=(self, other_t))

        def _bw() -> None:
            if self.requires_grad:
                self.grad += Tensor._unbroadcast(out.grad, self.data.shape)
            if other_t.requires_grad:
                other_t.grad += Tensor._unbroadcast(out.grad, other_t.data.shape)

        out._backward = _bw
        return out

    def __radd__(self, other: Any) -> "Tensor":
        return self.__add__(other)

    def __sub__(self, other: Any) -> "Tensor":
        other_t = other if isinstance(other, Tensor) else Tensor(other)
        out = Tensor(self.data - other_t.data, requires_grad=self.requires_grad or other_t.requires_grad, _children=(self, other_t))

        def _bw() -> None:
            if self.requires_grad:
                self.grad += Tensor._unbroadcast(out.grad, self.data.shape)
            if other_t.requires_grad:
                other_t.grad -= Tensor._unbroadcast(out.grad, other_t.data.shape)

        out._backward = _bw
        return out

    def __rsub__(self, other: Any) -> "Tensor":
        other_t = other if isinstance(other, Tensor) else Tensor(other)
        return other_t.__sub__(self)

    def __mul__(self, other: Any) -> "Tensor":
        other_t = other if isinstance(other, Tensor) else Tensor(other)
        out = Tensor(self.data * other_t.data, requires_grad=self.requires_grad or other_t.requires_grad, _children=(self, other_t))

        def _bw() -> None:
            if self.requires_grad:
                self.grad += Tensor._unbroadcast(out.grad * other_t.data, self.data.shape)
            if other_t.requires_grad:
                other_t.grad += Tensor._unbroadcast(out.grad * self.data, other_t.data.shape)

        out._backward = _bw
        return out

    def __rmul__(self, other: Any) -> "Tensor":
        return self.__mul__(other)

    def __truediv__(self, other: Any) -> "Tensor":
        return self * (1.0 / other)

    def __pow__(self, power: float) -> "Tensor":
        out = Tensor(self.data ** power, requires_grad=self.requires_grad, _children=(self,))

        def _bw() -> None:
            if self.requires_grad:
                self.grad += out.grad * power * (self.data ** (power - 1.0))

        out._backward = _bw
        return out

    def __matmul__(self, other: "Tensor") -> "Tensor":
        out = Tensor(self.data @ other.data, requires_grad=self.requires_grad or other.requires_grad, _children=(self, other))

        def _bw() -> None:
            if self.requires_grad:
                self.grad += out.grad @ np.swapaxes(other.data, -1, -2)
            if other.requires_grad:
                a2 = self.data.reshape(-1, self.data.shape[-1])
                g2 = out.grad.reshape(-1, out.grad.shape[-1])
                if other.data.ndim == 2:
                    other.grad += a2.T @ g2
                else:
                    other.grad += np.swapaxes(self.data, -1, -2) @ out.grad

        out._backward = _bw
        return out

    def sum(self, dim: Optional[int] = None, keepdim: bool = False) -> "Tensor":
        out = Tensor(np.sum(self.data, axis=dim, keepdims=keepdim), requires_grad=self.requires_grad, _children=(self,))

        def _bw() -> None:
            if self.requires_grad:
                g = out.grad
                if dim is not None and not keepdim:
                    g = np.expand_dims(g, axis=dim)
                self.grad += np.broadcast_to(g, self.data.shape)

        out._backward = _bw
        return out

    def mean(self, dim: Optional[int] = None) -> "Tensor":
        n = self.data.size if dim is None else self.data.shape[dim]
        return self.sum(dim=dim) / float(n)

    def backward(self) -> None:
        topo: List[Tensor] = []
        visited = set()

        def build(v: Tensor) -> None:
            if id(v) not in visited:
                visited.add(id(v))
                for ch in v._children:
                    build(ch)
                topo.append(v)

        build(self)
        self.grad = np.ones_like(self.data, dtype=np.float64)
        for v in reversed(topo):
            if v._backward is not None:
                v._backward()


def tensor(data: Any, dtype: Any = None, device: Any = None, requires_grad: bool = False) -> Tensor:
    return Tensor(data, requires_grad=requires_grad)


float64 = np.float64
float32 = np.float32


def tanh(x: Tensor) -> Tensor:
    t = np.tanh(x.data)
    out = Tensor(t, requires_grad=x.requires_grad, _children=(x,))

    def _bw() -> None:
        if x.requires_grad:
            x.grad += out.grad * (1.0 - t * t)

    out._backward = _bw
    return out


def cat(tensors: List[Tensor], dim: int = -1) -> Tensor:
    out = Tensor(np.concatenate([t.data for t in tensors], axis=dim), requires_grad=any(t.requires_grad for t in tensors), _children=tuple(tensors))

    def _bw() -> None:
        idx = 0
        for t in tensors:
            sz = t.data.shape[dim]
            if t.requires_grad:
                sl = [slice(None)] * out.grad.ndim
                sl[dim] = slice(idx, idx + sz)
                t.grad += out.grad[tuple(sl)]
            idx += sz

    out._backward = _bw
    return out


def clamp(x: Tensor, min_val: float, max_val: float) -> Tensor:
    c = np.clip(x.data, min_val, max_val)
    out = Tensor(c, requires_grad=x.requires_grad, _children=(x,))

    def _bw() -> None:
        if x.requires_grad:
            mask = (x.data >= min_val) & (x.data <= max_val)
            x.grad += out.grad * mask

    out._backward = _bw
    return out


class _NNModuleNamespace:
    class Parameter(Tensor):
        def __init__(self, data: Any):
            super().__init__(data, requires_grad=True)

    class Module:
        def __init__(self) -> None:
            self._modules: List[Any] = []
            self._params: List[Tensor] = []

        def __setattr__(self, name: str, value: Any) -> None:
            super().__setattr__(name, value)
            if isinstance(value, _NNModuleNamespace.Module):
                if not hasattr(self, "_modules"):
                    super().__setattr__("_modules", [])
                self._modules.append(value)
            elif isinstance(value, _NNModuleNamespace.Parameter):
                if not hasattr(self, "_params"):
                    super().__setattr__("_params", [])
                self._params.append(value)

        def parameters(self) -> List[Tensor]:
            ps = list(self._params)
            for m in self._modules:
                ps.extend(m.parameters())
            return ps

        def to(self, dev: Any) -> Any:
            return self

        def __call__(self, *args: Any, **kwargs: Any) -> Any:
            return self.forward(*args, **kwargs)

    class Linear(Module):
        def __init__(self, in_f: int, out_f: int):
            super().__init__()
            lim = np.sqrt(1.0 / max(in_f, 1))
            self.weight = _NNModuleNamespace.Parameter(np.random.uniform(-lim, lim, size=(out_f, in_f)))
            self.bias = _NNModuleNamespace.Parameter(np.random.uniform(-lim, lim, size=(out_f,)))

        def forward(self, x: Tensor) -> Tensor:
            w_t = Tensor(self.weight.data.T, requires_grad=True, _children=(self.weight,))

            def _bw_wt() -> None:
                self.weight.grad += w_t.grad.T

            w_t._backward = _bw_wt
            return x @ w_t + self.bias

    class LayerNorm(Module):
        def __init__(self, dim: int, eps: float = 1e-5):
            super().__init__()
            self.eps = eps
            self.weight = _NNModuleNamespace.Parameter(np.ones(dim, dtype=np.float64))
            self.bias = _NNModuleNamespace.Parameter(np.zeros(dim, dtype=np.float64))

        def forward(self, x: Tensor) -> Tensor:
            mu = np.mean(x.data, axis=-1, keepdims=True)
            var = np.var(x.data, axis=-1, keepdims=True)
            inv = 1.0 / np.sqrt(var + self.eps)
            x_hat = (x.data - mu) * inv
            y = x_hat * self.weight.data + self.bias.data
            out = Tensor(y, requires_grad=True, _children=(x, self.weight, self.bias))

            def _bw() -> None:
                dout = out.grad
                self.bias.grad += dout.sum(axis=tuple(range(dout.ndim - 1)))
                self.weight.grad += (dout * x_hat).sum(axis=tuple(range(dout.ndim - 1)))
                if x.requires_grad:
                    dxh = dout * self.weight.data
                    n = x.data.shape[-1]
                    x.grad += (1.0 / n) * inv * (n * dxh - dxh.sum(axis=-1, keepdims=True) - x_hat * (dxh * x_hat).sum(axis=-1, keepdims=True))

            out._backward = _bw
            return out

    class SiLU(Module):
        def forward(self, x: Tensor) -> Tensor:
            sig = 1.0 / (1.0 + np.exp(-np.clip(x.data, -30.0, 30.0)))
            out = Tensor(x.data * sig, requires_grad=x.requires_grad, _children=(x,))

            def _bw() -> None:
                if x.requires_grad:
                    x.grad += out.grad * (sig * (1.0 + x.data * (1.0 - sig)))

            out._backward = _bw
            return out

    class Sequential(Module):
        def __init__(self, *layers: Any):
            super().__init__()
            self.layers = list(layers)
            for l in self.layers:
                if isinstance(l, _NNModuleNamespace.Module):
                    self._modules.append(l)

        def forward(self, x: Tensor) -> Tensor:
            for l in self.layers:
                x = l(x)
            return x

    class functional:
        @staticmethod
        def softmax(x: Tensor, dim: int = -1) -> Tensor:
            ex = np.exp(x.data - np.max(x.data, axis=dim, keepdims=True))
            sm = ex / np.sum(ex, axis=dim, keepdims=True)
            out = Tensor(sm, requires_grad=x.requires_grad, _children=(x,))

            def _bw() -> None:
                if x.requires_grad:
                    dot = np.sum(out.grad * sm, axis=dim, keepdims=True)
                    x.grad += sm * (out.grad - dot)

            out._backward = _bw
            return out

        @staticmethod
        def mse_loss(pred: Tensor, target: Tensor) -> Tensor:
            return ((pred - target) ** 2).mean()

    class utils:
        @staticmethod
        def clip_grad_norm_(params: Iterable[Tensor], max_norm: float) -> float:
            ps = list(params)
            tot_sq = sum(float(np.sum(p.grad ** 2)) for p in ps)
            tot = float(np.sqrt(tot_sq))
            if tot > max_norm and tot > 1e-12:
                scale = max_norm / tot
                for p in ps:
                    p.grad *= scale
            return tot


nn = _NNModuleNamespace


class optim:
    class Adam:
        def __init__(self, params: Iterable[Tensor], lr: float = 1e-3, betas: Tuple[float, float] = (0.9, 0.999), eps: float = 1e-8):
            self.params = list(params)
            self.lr = lr
            self.b1, self.b2 = betas
            self.eps = eps
            self.t = 0
            self.m = [np.zeros_like(p.data) for p in self.params]
            self.v = [np.zeros_like(p.data) for p in self.params]

        def zero_grad(self) -> None:
            for p in self.params:
                p.grad.fill(0.0)

        def step(self) -> None:
            self.t += 1
            for i, p in enumerate(self.params):
                g = p.grad
                self.m[i] = self.b1 * self.m[i] + (1.0 - self.b1) * g
                self.v[i] = self.b2 * self.v[i] + (1.0 - self.b2) * (g * g)
                mh = self.m[i] / (1.0 - self.b1 ** self.t)
                vh = self.v[i] / (1.0 - self.b2 ** self.t)
                p.data -= self.lr * mh / (np.sqrt(vh) + self.eps)
