from dataclasses import replace

from alice.contracts import Event, RuntimeContractError

NODE_ID = "node_mvtzt93b_1b"


class SystemEventProcessor:
    def __init__(self, session):
        self.session = session

    def process(self, envelope):
        self.session.verify(envelope)
        if (envelope.source_node != "node_mvtzgvpn_y" or envelope.source_port != "port_mvtzm4i0_13"
                or not isinstance(envelope.payload, Event) or envelope.payload.name != "sender_metadata"):
            raise RuntimeContractError("Unsupported system metadata event")
        # Ignore identity-like text or payload fields; the transport session is
        # the only authority. This string uses the JSON's existing `id` type.
        return replace(envelope, payload=self.session.principal_id,
                       source_node=NODE_ID, source_port="port_mvtzt93b_1d")
