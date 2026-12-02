from dataclasses import replace

from alice.contracts import Event, RuntimeContractError

NODE_ID = "node_mvtzgvpn_y"


class EventRouter:
    def __init__(self, session):
        self.session = session

    def route(self, envelope):
        self.session.verify(envelope)
        if not isinstance(envelope.payload, Event) or envelope.payload.name != "user_text":
            raise RuntimeContractError("Text-only runtime cannot handle this event")
        text = envelope.payload.payload.get("text")
        if not isinstance(text, str):
            raise RuntimeContractError("Text event has no text payload")
        text_delivery = replace(envelope, payload=text, source_node=NODE_ID, source_port="port_mvtzgvpn_10")
        # The source JSON already has a system-event branch. Its metadata
        # delivery completes attribution for this same authenticated event.
        metadata = replace(envelope, payload=Event("sender_metadata", {}, envelope.payload.timestamp),
                           source_node=NODE_ID, source_port="port_mvtzm4i0_13")
        return text_delivery, metadata
