"""Calibrate shared boundary vectors or run an isolated development mechanism probe."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from safetensors.torch import save_file, load_file

from alice.memory.m72_codec import EventCodec
from training.m70_runtime import open_core
from training.m72_runtime import Runtime, SYSTEM, DECODE
from training.m72_write import fit_boundaries, fit_event


DEFAULT = dict(width=64, rank=384, layer=20, write_steps=36, write_lr=0.14,
               write_stop=0.001, write_contexts=4, max_event_tokens=32,
               boundary_steps=32, boundary_lr=0.14, system_prompt=SYSTEM, generation=DECODE)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("calibrate", "probe"))
    parser.add_argument("--dest", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--overrides", default="{}")
    args = parser.parse_args()
    config = {**DEFAULT, **json.loads(args.overrides), "seed": args.seed}
    core = open_core(Path("models/m7-qwen3-0.6b"))
    codec = EventCodec(core.hidden_size, config["width"], config["rank"], config["seed"]).to(core.device)
    root = args.dest
    root.mkdir(parents=True, exist_ok=True)
    config_path = root / "config.json"
    ckpt_path = root / "bridge.safetensors"
    if config_path.exists() or ckpt_path.exists():
        if args.action == "calibrate" or json.loads(config_path.read_text()) != config:
            raise FileExistsError("Use a fresh experiment directory for changed codec settings")
        codec.load_state_dict(load_file(ckpt_path))
    else:
        losses = fit_boundaries(core, codec, config)
        print("transition fit", losses[0], losses[-1], flush=True)
        save_file({k: v.detach().cpu() for k, v in codec.state_dict().items()}, ckpt_path)
        (root / "calibration.json").write_text(json.dumps(losses))
        config_path.write_text(json.dumps(config, ensure_ascii=False, indent=2))
    if args.action == "probe":
        # Fixed retrieval is a mechanism-only diagnostic and cannot qualify.
        class Isolated(torch.nn.Module):
            def classify(self, core, prompt):
                return "preference", self.op
        reader = Isolated()
        run = Runtime(core, codec, reader, config)
        bank = run.empty()
        results = []
        for value in ("малина", "профитроли", "зелёный чай"):
            trace = []
            weights, end = fit_event(core, codec, config, value, trace=trace)
            bank = {"weights": torch.cat((bank["weights"], weights[None].cpu())),
                    "boundary": torch.cat((bank["boundary"], end[None].cpu())),
                    "domains": torch.cat((bank["domains"], torch.tensor([0])))}
            for mode, prompt in (("current", "Что ты любишь сейчас?"), ("timeline", "Восстанови все предпочтения с начала.")):
                reader.op = mode
                out = run.generate(bank, prompt)
                print(value, mode, out["text"], trace[-1], flush=True)
                results.append(dict(value=value, mode=mode, trace=trace, **out))
        (root / "mechanism.json").write_text(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
