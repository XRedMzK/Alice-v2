"""Run a tiny random CPU fixture, without pretrained artifacts."""
import torch
from alice.cli import tiny_config
from alice.native import AliceNativeCore
from alice.native.generation import generate


def main():
    torch.manual_seed(7)
    model = AliceNativeCore(tiny_config()).eval()
    prefix = torch.tensor([[1, 11, 12]], dtype=torch.long)
    with torch.inference_mode():
        logits = model(prefix)
    result = generate(model, prefix, 3, valid_token_ids=list(range(64)))
    print("Random CPU fixture; outputs are not meaningful language.")
    print("Logits shape:", tuple(logits.shape))
    print("Generated IDs:", result.token_ids)


if __name__ == "__main__":
    main()
