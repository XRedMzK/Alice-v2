"""Frozen M7 adapter for the original Qwen3 instruct checkpoint."""
from __future__ import annotations

from contextlib import contextmanager, ExitStack
from dataclasses import asdict, dataclass
from importlib.metadata import version
import hashlib
import json
from pathlib import Path
import platform
from threading import RLock

import torch
from torch import nn


QWEN_MODEL_ID = "Qwen/Qwen3-0.6B"
QWEN_REVISION = "c1899de289a04d12100db370d81485cdf75e47ca"
QWEN_MODEL_PATH = Path("models/m7-qwen3-0.6b")
QWEN_HOOK_SCHEMA = "qwen3-post-decoder-layer-hidden-delta.v1"
QWEN_INSERTION_LAYERS = (9, 18)
QWEN_ATTENTION_IMPLEMENTATION = "sdpa"
_TOKENIZER_FILES = ("merges.txt", "tokenizer.json", "tokenizer_config.json", "vocab.json")
_CHECKPOINT_HASHES = {
    "config.json": "660db3b73d788119c04535e48cf9be5f55bc3100841a718637ae695b442f27dd",
    "generation_config.json": "2325da0f15bb848e018c5ae071b7943332e9f871d6b60e2ed22ca97d4cb993d2",
    "merges.txt": "8831e4f1a044471340f7c0a83d7bd71306a5b867e95fd870f74d0c5308a904d5",
    "model.safetensors": "f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b",
    "tokenizer.json": "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4",
    "tokenizer_config.json": "d5d09f07b48c3086c508b30d1c9114bd1189145b74e982a265350c923acd8101",
    "vocab.json": "ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910",
}
_GENERATION_RNG_LOCK = RLock()


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def _object_sha256(value):
    return hashlib.sha256(_canonical(value)).hexdigest()


def verify_qwen_checkpoint(directory):
    """Fingerprint the local snapshot before either model or tokenizer can load."""
    directory = Path(directory)
    actual = {}
    for name, expected in _CHECKPOINT_HASHES.items():
        path = directory / name
        with path.open("rb") as stream:
            actual[name] = hashlib.file_digest(stream, "sha256").hexdigest()
        if actual[name] != expected:
            raise ValueError(f"Pinned Qwen checkpoint file SHA256 differs: {path}")
    architecture = {
        "model_id": QWEN_MODEL_ID,
        "revision": QWEN_REVISION,
        "config_sha256": actual["config.json"],
        "hook_schema": QWEN_HOOK_SCHEMA,
        "insertion_layers": list(QWEN_INSERTION_LAYERS),
    }
    return {
        **architecture,
        "core_arch_hash": _object_sha256(architecture),
        "checkpoint_sha256": actual["model.safetensors"],
        "tokenizer_sha256": _object_sha256({name: actual[name] for name in _TOKENIZER_FILES}),
        "files_sha256": actual,
    }


def download_qwen_checkpoint(directory=QWEN_MODEL_PATH):
    """Fetch only files from the pinned official snapshot into a new M7 path."""
    from huggingface_hub import snapshot_download

    directory = Path(directory)
    snapshot_download(QWEN_MODEL_ID, revision=QWEN_REVISION, local_dir=directory,
                      allow_patterns=[*_CHECKPOINT_HASHES, "LICENSE"])
    verify_qwen_checkpoint(directory)
    return directory


@dataclass(frozen=True)
class QwenGenerationConfig:
    seed: int = 1729
    max_new_tokens: int = 16

    def __post_init__(self):
        if type(self.seed) is not int or not 0 <= self.seed < 2**63:
            raise ValueError("Qwen generation seed must be a bounded nonnegative integer")
        if type(self.max_new_tokens) is not int or self.max_new_tokens < 1:
            raise ValueError("Qwen max_new_tokens must be a positive integer")

    def manifest(self):
        return {
            **asdict(self),
            "enable_thinking": False,
            "do_sample": False,
            "num_beams": 1,
            "temperature": 1.0,
            "top_k": 50,
            "top_p": 1.0,
            "bos_token_id": 151643,
            "pad_token_id": 151643,
            "eos_token_id": [151645, 151643],
            "use_cache": False,
            "disable_compile": True,
            "return_dict_in_generate": False,
        }

    def _transformers_config(self):
        from transformers import GenerationConfig

        unused_by_generation = {"seed", "enable_thinking"}
        return GenerationConfig(**{name: value for name, value in self.manifest().items()
                                   if name not in unused_by_generation})


class QwenCoreAdapter(nn.Module):
    """Isolate temporary hidden-state hooks from the frozen pretrained Core.

    Each registered callback returns an additive delta immediately after a
    zero-based decoder layer. Forward leaves autograd enabled for external
    Bridge and W_mem tensors. Generation uses ordinary HF greedy decoding of
    full prefixes and returns all generated IDs, including any stop token.
    """

    def __init__(self, model, tokenizer, checkpoint_manifest, *, insertion_layers=QWEN_INSERTION_LAYERS):
        super().__init__()
        self.model = model
        self.tokenizer = tokenizer
        self.checkpoint_manifest = checkpoint_manifest
        self.insertion_layers = tuple(insertion_layers)
        if (not self.insertion_layers or tuple(sorted(set(self.insertion_layers))) != self.insertion_layers
                or self.insertion_layers[0] < 0 or self.insertion_layers[-1] >= len(model.model.layers)):
            raise ValueError("Qwen insertion layers must be ordered, distinct decoder indices")
        self._execution_lock = RLock()
        self.model.requires_grad_(False)
        self.eval()

    @classmethod
    def from_pretrained(cls, path=QWEN_MODEL_PATH, *, device="cuda", dtype=torch.bfloat16):
        from transformers import AutoModelForCausalLM, AutoTokenizer

        if version("transformers") != "5.6.2" or version("tokenizers") != "0.22.1":
            raise RuntimeError("M7 Qwen requires Transformers 5.6.2 and tokenizers 0.22.1")
        manifest = verify_qwen_checkpoint(path)
        tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True, trust_remote_code=False,
                                                  use_fast=True)
        config = json.loads((Path(path) / "tokenizer_config.json").read_text(encoding="utf-8"))
        if not tokenizer.is_fast or tokenizer.chat_template != config["chat_template"]:
            raise ValueError("Qwen fast tokenizer or pinned chat template differs")
        model = AutoModelForCausalLM.from_pretrained(
            path, local_files_only=True, trust_remote_code=False, use_safetensors=True,
            dtype=dtype, attn_implementation=QWEN_ATTENTION_IMPLEMENTATION,
        ).to(device)
        if model.config.model_type != "qwen3" or len(model.model.layers) != 28 or model.config.hidden_size != 1024:
            raise ValueError("Pinned Qwen decoder architecture differs")
        return cls(model, tokenizer, manifest)

    @property
    def device(self):
        return next(self.model.parameters()).device

    @property
    def hidden_size(self):
        return self.model.config.hidden_size

    def train(self, mode=True):
        return super().train(False)

    def render_prompt(self, system_prompt, user_prompt):
        return self.tokenizer.apply_chat_template(
            [{"role": "system", "content": system_prompt}, {"role": "user", "content": user_prompt}],
            tokenize=False, add_generation_prompt=True, enable_thinking=False,
        )

    def encode(self, system_prompt, user_prompt):
        prompt = self.render_prompt(system_prompt, user_prompt)
        return dict(self.tokenizer(prompt, add_special_tokens=False, return_tensors="pt",
                                   return_attention_mask=True).to(self.device))

    @contextmanager
    def _with_bridge(self, bridge_hook):
        # The model's hook registry is shared by all calls, including baseline calls.
        with self._execution_lock, ExitStack() as stack:
            for layer in self.insertion_layers if bridge_hook is not None else ():
                def inject(_module, _args, hidden, *, layer=layer):
                    delta = bridge_hook(layer, hidden)
                    if (not isinstance(delta, torch.Tensor) or not delta.is_floating_point()
                            or delta.shape != hidden.shape or delta.device != hidden.device):
                        raise ValueError("Qwen Bridge delta must match the decoder hidden tensor")
                    return hidden + delta.to(dtype=hidden.dtype)

                handle = self.model.model.layers[layer].register_forward_hook(inject)
                stack.callback(handle.remove)
            yield

    def forward(self, input_ids, attention_mask, *, bridge_hook=None, output_hidden_states=False, logits_to_keep=0):
        with self._with_bridge(bridge_hook):
            return self.model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False,
                              output_hidden_states=output_hidden_states, logits_to_keep=logits_to_keep)

    @torch.no_grad()
    def generate(self, input_ids, attention_mask, *, bridge_hook=None, generation=QwenGenerationConfig()):
        devices = [input_ids.device.index] if input_ids.is_cuda else []
        with _GENERATION_RNG_LOCK, torch.random.fork_rng(devices=devices), self._with_bridge(bridge_hook):
            torch.random.default_generator.manual_seed(generation.seed)
            for index in devices:
                torch.cuda.default_generators[index].manual_seed(generation.seed)
            generated = self.model.generate(input_ids=input_ids, attention_mask=attention_mask,
                                            generation_config=generation._transformers_config())
        return generated[:, input_ids.shape[1]:]

    def weight_sha256(self):
        """Hash current in-memory weights for before-and-after freeze checks."""
        digest = hashlib.sha256()
        with self._execution_lock:
            for name, tensor in sorted(self.model.named_parameters()):
                value = tensor.detach().cpu().contiguous()
                digest.update(_canonical([name, list(value.shape), str(value.dtype)]))
                digest.update(memoryview(value.reshape(-1).view(torch.uint8).numpy()))
        return digest.hexdigest()

    def environment_manifest(self):
        packages = ("torch", "transformers", "tokenizers", "huggingface_hub", "safetensors", "jinja2", "numpy")
        parameters = next(self.model.parameters())
        runtime = {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "packages": {package: version(package) for package in packages},
            "device": str(parameters.device),
            "dtype": str(parameters.dtype),
            "attention_implementation": self.model.config._attn_implementation,
            "torch_cuda": torch.version.cuda,
            "torch_cudnn": torch.backends.cudnn.version(),
            "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
            "float32_matmul_precision": torch.get_float32_matmul_precision(),
        }
        if parameters.is_cuda:
            runtime.update(gpu=torch.cuda.get_device_name(parameters.device),
                           capability=list(torch.cuda.get_device_capability(parameters.device)))
        return runtime
