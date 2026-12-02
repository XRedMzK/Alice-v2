import json
import math

from alice.contracts import CoreResult, GeneratedText, InvalidCoreResult, Message, Role, UnsupportedOperation

NODE_ID = "node_mvu1wi1i_2z"
KNOWN_OPS = frozenset({"THINK", "ANSWER", "STOP", "READ", "WRITE", "CALL", "PLAN", "LEARN", "WAIT"})


def _unique_pairs(pairs):
    value = {}
    for key, item in pairs:
        if key in value:
            raise InvalidCoreResult("Duplicate result key")
        value[key] = item
    return value


class ResponseCycle:
    def __init__(self, protocol_mode="bootstrap"):
        if protocol_mode not in {"bootstrap", "structured"}:
            raise ValueError("Protocol mode must be bootstrap or structured")
        self.protocol_mode = protocol_mode

    def interpret(self, generated: GeneratedText, step_id: int) -> CoreResult:
        if not isinstance(generated, GeneratedText) or not isinstance(generated.text, str):
            raise InvalidCoreResult("Generator returned an invalid payload")
        if not generated.token_ids or any(type(token) is not int or token < 0 for token in generated.token_ids):
            raise InvalidCoreResult("Generation contains no valid generated token IDs")
        if len(generated.text) > 1_000_000:
            raise InvalidCoreResult("Generated text exceeds the result limit")
        if self.protocol_mode == "bootstrap":
            if generated.text == "":
                raise InvalidCoreResult("Model generated empty text; no answer was substituted")
            return CoreResult("ANSWER", generated.text, {}, step_id, protocol_source="bootstrap_text_to_answer")
        try:
            value = json.loads(generated.text, object_pairs_hook=_unique_pairs,
                               parse_constant=lambda _: (_ for _ in ()).throw(InvalidCoreResult("Non-finite result number")))
        except (json.JSONDecodeError, TypeError) as exc:
            raise InvalidCoreResult("Model output is not a complete structured result") from exc
        if not isinstance(value, dict) or set(value) - {"op", "content", "args", "step_id", "confidence_hint"}:
            raise InvalidCoreResult("Unexpected structured result fields")
        if not {"op", "content", "args", "step_id"}.issubset(value):
            raise InvalidCoreResult("Missing structured result fields")
        op = value["op"]
        if not isinstance(op, str) or op not in KNOWN_OPS:
            raise InvalidCoreResult("Unknown operation")
        if op not in {"THINK", "ANSWER", "STOP"}:
            raise UnsupportedOperation(f"Operation {op} is disabled in text-only M2")
        if type(value["step_id"]) is not int or value["step_id"] != step_id:
            raise InvalidCoreResult("Result step_id does not match this invocation")
        if not isinstance(value["content"], str) or not isinstance(value["args"], dict) or value["args"]:
            raise InvalidCoreResult("Invalid content/args")
        confidence = value.get("confidence_hint")
        if confidence is not None and (type(confidence) not in {float, int} or not math.isfinite(confidence) or not 0 <= confidence <= 1):
            raise InvalidCoreResult("Invalid confidence_hint")
        if op in {"THINK", "ANSWER"} and value["content"] == "":
            raise InvalidCoreResult("THINK and ANSWER require non-empty content")
        return CoreResult(op, value["content"], value["args"], step_id, confidence, "model_structured")

    def answer_message(self, result: CoreResult, event_id: str, session_id: str, token_ids=()) -> Message:
        """Emit the JSON graph's message payload at the Thinking→Output boundary."""
        if not isinstance(result, CoreResult) or result.op != "ANSWER" or not isinstance(result.content, str) or result.content == "":
            raise InvalidCoreResult("Only an actual non-empty ANSWER becomes an outgoing message")
        return Message(event_id, Role.AGENT, "alice", result.content, session_id,
                       tuple(token_ids), step_id=result.step_id)
