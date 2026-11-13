"""Synthetic tensor-interface demonstration, not trained language Recall.

Run: python examples/memory_tensors.py
No weights, text corpus or persistent bank is required or written.
"""
import torch
from torch.nn import functional as F

from alice.bridge import BridgeConfig, GatedMemoryBridge
from alice.memory import BankBinding, FastMemory, MemoryAuthority, NeuralMemoryReader
from alice.runtime import LocalSession


def main():
    torch.set_num_threads(1)
    authority = MemoryAuthority(LocalSession.create())
    session = authority.local_session
    write = authority.grant(session, session.user_scope, "write")
    read = authority.grant(session, session.user_scope, "read")
    bridge = GatedMemoryBridge(BridgeConfig(core_dim=16, memory_dim=8, num_heads=2, head_dim=4))
    hidden = torch.randn(1, 5, 16, generator=torch.Generator().manual_seed(914))
    # Trusted synthetic preparation: the key is an invented hidden-state anchor.
    # A real host must obtain this anchor from the compatible frozen Core before
    # the first insertion; it must never derive the query from an answer oracle.
    key = F.normalize(bridge.semantic.encode_key(hidden[:, 2:3]).detach(), dim=-1)[0, 0]
    bank = FastMemory(4, 8, authority=authority, scope=session.user_scope)
    confirmed = authority.confirm_event(write, event_id="example-confirmed-write",
                                        key_id="example-entry", source_id="synthetic-example")
    bank.update(confirmed, key, torch.eye(8)[1])
    reader = NeuralMemoryReader(bridge, authority,
                                [BankBinding(session.user_scope, read, fast=bank)], mode="fast")
    reader.begin([3])
    with torch.no_grad():
        delta = reader(4, hidden)
    assert torch.equal(delta[:, :2], torch.zeros_like(delta[:, :2]))
    assert torch.isfinite(delta).all() and delta[:, 2:].norm() > 0
    print("Authorized hidden-state delta shape:", tuple(delta.shape))
    print("Earlier prefix positions unchanged:", True)
    print("This checks a neural tensor interface, not answer-generation quality.")


if __name__ == "__main__":
    main()
