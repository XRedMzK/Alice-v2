"""Small source-only CLI. All optional artifacts are supplied by the caller."""
from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path


def tiny_config():
    from alice.native import NativeConfig
    return NativeConfig(vocab_size=64, hidden_size=32, intermediate_size=64,
                        num_hidden_layers=4, num_attention_heads=2,
                        num_key_value_heads=1, head_dim=16, backend="reference",
                        max_position_embeddings=64, block_size=4, bridge_layers=(1, 3))


def smoke():
    import torch
    from alice.native import AliceNativeCore
    from alice.native.generation import generate
    torch.manual_seed(7)
    model = AliceNativeCore(tiny_config()).eval()
    ids = torch.tensor([[1, 11, 12]], dtype=torch.long)
    with torch.inference_mode():
        logits = model(ids)
    if not torch.isfinite(logits).all():
        raise RuntimeError("Non-finite smoke-test logits")
    result = generate(model, ids, max_new_tokens=3, valid_token_ids=list(range(64)))
    print(json.dumps({"random_fixture": True, "backend": "reference", "device": "cpu",
                      "parameters": sum(p.numel() for p in model.parameters()),
                      "logits_shape": list(logits.shape), "token_ids": result.token_ids,
                      "stop_reason": result.stop_reason}))


def _generate(args):
    import torch
    from alice.native import NativeConfig, AliceNativeCore
    from alice.native.generation import generate
    from alice.native.tokenizer import NativeTokenizer
    config = NativeConfig.from_dict(json.loads(Path(args.config).read_text(encoding="utf-8")))
    tokenizer = NativeTokenizer(args.tokenizer)
    if tokenizer.vocab_size > config.vocab_size:
        raise ValueError("Tokenizer exceeds configured model vocabulary")
    model = AliceNativeCore(config).to(args.device)
    # Only a caller-supplied pure state_dict is accepted, without pickle globals.
    try:
        state = torch.load(args.weights, map_location="cpu", weights_only=True)
    except (pickle.UnpicklingError, EOFError) as exc:
        raise ValueError("Invalid or unsupported model state file") from exc
    if not isinstance(state, dict) or not all(isinstance(k, str) and isinstance(v, torch.Tensor)
                                               for k, v in state.items()):
        raise ValueError("Expected a pure model state_dict mapping names to tensors")
    if config.tie_word_embeddings and {"embed_tokens.weight", "lm_head.weight"} <= state.keys():
        if not torch.equal(state["embed_tokens.weight"], state["lm_head.weight"]):
            raise ValueError("Tied embedding and LM head state must be identical")
    model.load_state_dict(state, strict=True)
    ids = [tokenizer.bos_token_id] + tokenizer.encode_user_text(args.prompt)
    prefix = torch.tensor([ids], dtype=torch.long, device=args.device)
    reserved = {tokenizer.pad_token_id, tokenizer.bos_token_id, tokenizer.unk_token_id,
                tokenizer.think_token_id, tokenizer.answer_token_id}
    valid = [i for i in range(tokenizer.vocab_size) if i not in reserved]
    result = generate(model, prefix, args.max_new_tokens, valid_token_ids=valid,
                      eos_token_ids=(tokenizer.eos_token_id,),
                      stop_token_ids=(tokenizer.stop_token_id,), temperature=args.temperature,
                      time_limit_s=args.time_limit)
    print(tokenizer.decode(result.token_ids, skip_special_tokens=True))


def main(argv=None):
    parser = argparse.ArgumentParser(description="Alice V2 source-only research interfaces")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("info", help="Show default architecture without allocating weights")
    sub.add_parser("smoke", help="Run a tiny random CPU model; no language quality implied")
    gen = sub.add_parser("generate", help="Generate with your own compatible artifacts")
    gen.add_argument("--config", required=True)
    gen.add_argument("--tokenizer", required=True)
    gen.add_argument("--weights", required=True, help="Pure PyTorch state_dict; trusted local file")
    gen.add_argument("--prompt", required=True)
    gen.add_argument("--device", default="cpu")
    gen.add_argument("--max-new-tokens", type=int, default=32)
    gen.add_argument("--temperature", type=float, default=0.0)
    gen.add_argument("--time-limit", type=float, default=30.0)
    args = parser.parse_args(argv)
    try:
        if args.command == "info":
            from alice.native import NativeConfig
            config = NativeConfig()
            print(json.dumps({"parameters": config.parameter_count(), "config": config.to_dict()}, indent=2))
        elif args.command == "smoke":
            smoke()
        else:
            _generate(args)
    except (ValueError, OSError, RuntimeError, ImportError) as exc:
        parser.exit(2, f"alice: {exc}\n")
