from dataclasses import replace

from alice.contracts import RuntimeContractError, TokenSequence

NODE_ID = "node_mvtzom0r_17"


class TextProcessor:
    def __init__(self, tokenizer, session):
        self.tokenizer, self.session = tokenizer, session

    def process(self, envelope):
        self.session.verify(envelope)
        if (envelope.source_node != "node_mvtzgvpn_y" or envelope.source_port != "port_mvtzgvpn_10"
                or not isinstance(envelope.payload, str)):
            raise RuntimeContractError("TextProcessor expects text")
        ids = tuple(self.tokenizer.encode_user_text(envelope.payload))
        if not ids or any(type(token) is not int or not 0 <= token < self.tokenizer.vocab_size for token in ids):
            raise RuntimeContractError("Tokenizer returned invalid token IDs")
        return replace(envelope, payload=TokenSequence(ids, envelope.payload),
                       source_node=NODE_ID, source_port="port_mvtzom0r_19")
