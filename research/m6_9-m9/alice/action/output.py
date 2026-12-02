from alice.contracts import Message, OutputDelivery, Role, RuntimeContractError

NODE_ID = "node_mvu4fu7a_5k"


class OutputInterface:
    def __init__(self, session):
        self.session = session
        self._delivered = set()

    def deliver(self, message: Message) -> OutputDelivery:
        if (not isinstance(message, Message) or message.role is not Role.AGENT or message.speaker_id != "alice"
                or message.session_id != self.session.session_id
                or not isinstance(message.content, str) or message.content == ""):
            raise RuntimeContractError("OutputInterface accepts an attributed non-empty agent message only")
        if message.event_id in self._delivered:
            raise RuntimeContractError("Answer was already delivered")
        self._delivered.add(message.event_id)
        return OutputDelivery(message.content, message)

    def clear(self):
        self._delivered.clear()
