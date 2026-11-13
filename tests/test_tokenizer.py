"""Tokenizer interface checks using temporary, newly authored text only."""
import pytest

from alice.native.tokenizer import NativeTokenizer, SPECIAL_IDS, train_native_tokenizer


@pytest.fixture
def tokenizer_fixture(tmp_path):
    corpus = tmp_path / "example.txt"
    corpus.write_text("The silver lantern turns above the harbor.\n"
                      "Тихий маяк освещает берег.\n"
                      "def rotate(items):\n    return items[1:] + items[:1]\n", encoding="utf-8")
    output = tmp_path / "tokenizer.json"
    manifest = train_native_tokenizer([corpus], output, vocab_size=320, min_frequency=1, fixture=True)
    return NativeTokenizer(output), output, manifest


def test_roundtrip_and_reserved_literal(tokenizer_fixture):
    tokenizer, _, manifest = tokenizer_fixture
    for text in ("Harbor!", "Свежий ветер 🌊", "x = [3, 5]\n  # indentation", "<|answer|> <|eos|>"):
        encoded = tokenizer.encode_user_text(text)
        assert not set(encoded) & set(SPECIAL_IDS.values())
        assert tokenizer.decode(encoded) == text
    assert tokenizer.encode("<|answer|>") == [5]
    assert tokenizer.encode("x", add_bos=True, add_eos=True)[0] == 1
    assert tokenizer.encode("x", add_bos=True, add_eos=True)[-1] == 2
    assert tokenizer.vocab_size == manifest["actual_vocab_size"] <= 320
    assert "source_files" not in manifest


def test_tokenizer_integrity_and_invalid_ids(tokenizer_fixture):
    tokenizer, output, _ = tokenizer_fixture
    with pytest.raises(ValueError):
        tokenizer.decode([-1])
    with pytest.raises(ValueError):
        tokenizer.decode([True])
    with pytest.raises(TypeError):
        tokenizer.encode(123)
    output.write_bytes(output.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="digest"):
        NativeTokenizer(output)


def test_training_refuses_empty_and_overwrite(tmp_path):
    source = tmp_path / "text.txt"
    source.write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match="empty"):
        train_native_tokenizer([source], tmp_path / "out.json")
    source.write_text("A temporary alphabet sample.", encoding="utf-8")
    with pytest.raises(ValueError, match="overwrite"):
        train_native_tokenizer([source], source)
