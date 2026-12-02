"""Real handler chain for the original graph's text route.

The caller supplies its actual AliceNativeCore decode callback. Fixtures in unit tests
exercise routing only and are never a runtime fallback.
"""
from collections import deque

from alice.action.output import OutputInterface
from alice.cognition.cycle import ResponseCycle
from alice.contracts import ContextBudgetExceeded, GeneratedText, InvalidCoreResult, MemoryNotFound, RuntimeContractError, StateRecord, TurnResult, UnsupportedOperation
from alice.perception.assembler import MessageAssembler
from alice.perception.input import InputInterface
from alice.perception.router import EventRouter
from alice.perception.system import SystemEventProcessor
from alice.perception.text import TextProcessor
from alice.workspace.context import ContextManager


class Pipeline:
    def __init__(self, tokenizer, generate_text, session, context_limit=2048, max_new_tokens=128,
                 protocol_mode="bootstrap", max_think_steps=4, max_total_tokens=512, weights_ref=None):
        for name, value, minimum in (("max_new_tokens", max_new_tokens, 1), ("max_think_steps", max_think_steps, 0), ("max_total_tokens", max_total_tokens, 1)):
            if type(value) is not int or value < minimum:
                raise ValueError(f"Invalid {name}")
        self.session, self.generate_text = session, generate_text
        self.max_new_tokens, self.max_think_steps, self.max_total_tokens = max_new_tokens, max_think_steps, max_total_tokens
        self.protocol_mode = protocol_mode
        if weights_ref is not None and not isinstance(weights_ref, dict):
            raise ValueError("weights_ref must be the resolved registry reference mapping")
        self.weights_ref = dict(weights_ref) if weights_ref is not None else None
        self.input = InputInterface(session)
        self.router = EventRouter(session)
        self.text = TextProcessor(tokenizer, session)
        self.system = SystemEventProcessor(session)
        self.assembler = MessageAssembler(session)
        self.context = ContextManager(tokenizer, session, context_limit, max_new_tokens)
        self.cycle = ResponseCycle(protocol_mode)
        self.output = OutputInterface(session)
        self.step_id = 0

    @property
    def messages(self):
        return self.context.messages

    def reset(self):
        self.context.clear()
        self.assembler.clear()
        self.output.clear()

    def respond(self, text):
        trace, all_tokens = [], []
        stop_reason, event_id = None, None

        def record(node_id, in_port, out_port, payload_type, edge_id=None, **extra):
            trace.append({"node_id": node_id, "input_port": in_port, "output_port": out_port,
                          "type": payload_type, "edge_id": edge_id, "event_id": event_id,
                          "session_id": self.session.session_id, "step_id": self.step_id, **extra})

        def finish(status, answer=None, error=None):
            return TurnResult(status, answer, trace, tuple(all_tokens), stop_reason, self.protocol_mode,
                              error, event_id, self.session.session_id, self.messages)

        try:
            self.step_id += 1
            envelope = self.input.receive(text, self.step_id)
            event_id = envelope.event_id
            record("node_mvu3xo7a_4k", None, "port_mvu3xo7a_4m", "text", delivery="next_step")
            record("node_mvtzc6fi_s", "port_mvtzc6fi_t", "port_mvtzc6fi_u", "event", "edge_mvtzhnyv_11",
                   authentication=self.session.authentication)
            text_event, system_event = self.router.route(envelope)
            record("node_mvtzgvpn_y", "port_mvtzgvpn_z", "port_mvtzgvpn_10", "text", "edge_mvtzp51e_1a")
            record("node_mvtzgvpn_y", "port_mvtzgvpn_z", "port_mvtzm4i0_13", "event", "edge_mvtzycw4_1f")
            token_event = self.text.process(text_event)
            record("node_mvtzom0r_17", "port_mvtzom0r_18", "port_mvtzom0r_19", "tokens", "edge_mvu030qe_1k",
                   input_tokens=len(token_event.payload.token_ids))
            sender_event = self.system.process(system_event)
            record("node_mvtzt93b_1b", "port_mvtzt93b_1c", "port_mvtzt93b_1d", "id", "edge_mvu033dp_1l")
            assert self.assembler.accept_tokens(token_event) is None
            message = self.assembler.accept_sender(sender_event)
            if message is None:
                raise RuntimeContractError("Message join did not complete")
            record("node_mvu02g9g_1g", "port_mvu02g9g_1h+port_mvu02pit_1j", "port_mvu02g9g_1i", "message", "edge_mvu0p9yi_2g")
            self.context.accept_user(message)
            queue = deque(["generate"])
            think_count = 0
            while queue:
                queue.popleft()  # A bounded next_step event, never recursive Core calls.
                remaining = min(self.max_new_tokens, self.max_total_tokens - len(all_tokens))
                if remaining <= 0:
                    return finish("BUDGET_EXCEEDED", error="Generated token budget exhausted")
                ids, snapshot = self.context.prepare(reserve=remaining, step_id=self.step_id)
                record("node_mvu0nr4y_26", "port_mvu0nr4y_27", "port_mvu0nr4y_28", "context", "edge_mvu1d8rb_2v",
                       prompt_tokens=len(ids), message_count=len(snapshot["messages"]))
                generated = self.generate_text(ids, remaining)
                if not isinstance(generated, GeneratedText):
                    raise InvalidCoreResult("AliceNativeCore callback did not return GeneratedText")
                if (not isinstance(generated.text, str) or not isinstance(generated.stop_reason, str)
                        or not isinstance(generated.token_ids, (tuple, list))):
                    raise InvalidCoreResult("Generator returned malformed text, token IDs or stop reason")
                if len(generated.token_ids) > remaining:
                    raise InvalidCoreResult("Generator exceeded requested token budget")
                if any(type(token) is not int or not 0 <= token < self.text.tokenizer.vocab_size
                       for token in generated.token_ids):
                    raise InvalidCoreResult("Generator returned IDs outside the actual tokenizer vocabulary")
                all_tokens.extend(generated.token_ids)
                stop_reason = generated.stop_reason
                record("node_mvu1cpw5_2s", "port_mvu1cpw5_2t", "port_mvu1cpw5_2u", "core_result", "edge_mvu25p65_3d",
                       generated_tokens=len(generated.token_ids), stop_reason=stop_reason,
                       weights_input_port="port_mvu370e2_3u", core_weights_ref=self.weights_ref,
                       protocol_adapter="bootstrap_text_to_answer" if self.protocol_mode == "bootstrap" else "none")
                if stop_reason in {"cancelled", "cancel", "SIGINT", "SIGTERM"}:
                    return finish("CANCELLED")
                if stop_reason in {"time_limit", "timeout", "memory_limit"}:
                    return finish("BUDGET_EXCEEDED", error=f"Generation stopped: {stop_reason}")
                if stop_reason in {"stop", "stop_token"}:
                    return finish("MODEL_STOP")
                if stop_reason == "eos" and generated.text == "":
                    return finish("MODEL_EOS")
                if stop_reason not in {"eos", "stop", "stop_token", "max_new_tokens", "max_tokens", "length"}:
                    raise InvalidCoreResult(f"Unknown generation stop reason: {stop_reason}")
                result = self.cycle.interpret(generated, self.step_id)
                record("node_mvu1wi1i_2z", "port_mvu1wi1i_30", "port_mvu1xc5j_33" if result.op == "ANSWER" else "port_mvu1wi1i_31",
                       "message" if result.op == "ANSWER" else "state_record", op=result.op,
                       protocol_source=result.protocol_source)
                if result.op == "STOP":
                    return finish("MODEL_STOP")
                if result.op == "THINK":
                    think_count += 1
                    if think_count > self.max_think_steps:
                        return finish("BUDGET_EXCEEDED", error="THINK limit exhausted")
                    self.context.think(StateRecord(result.content, 1, self.step_id, "model_generated", self.session.session_id,
                                                   event_id=event_id))
                    record("node_mvu1wi1i_2z", "port_mvu1wi1i_30", "port_mvu1wi1i_31", "state_record", "edge_mvu2oe9x_3e", delivery="next_step")
                    self.step_id += 1
                    queue.append("generate")
                    continue
                outgoing = self.cycle.answer_message(result, event_id, self.session.session_id, generated.token_ids)
                delivery = self.output.deliver(outgoing)
                record("node_mvu4fu7a_5k", "port_mvu4fu7a_5l", "port_mvu4fu7a_5m", "text", "edge_mvu4h4ml_5q")
                self.context.accept_agent(delivery.feedback)
                record("node_mvu4fu7a_5k", "port_mvu4fu7a_5l", "port_mvu4g747_5n", "message", "edge_mvu4hp4s_5s", delivery="next_step")
                record("node_mvu3xo7a_4k", "port_mvu4h1mu_5p", None, "text")
                return finish("ANSWER", delivery.text)
            return finish("ERROR", error="Generation queue ended without terminal result")
        except MemoryNotFound:
            stop_reason='memory_not_found'
            record('node_alice_v2_neural_memory_reader',None,None,'memory_control',decision='MEMORY_NOT_FOUND')
            return finish('MEMORY_NOT_FOUND')
        except ContextBudgetExceeded as exc:
            return finish("CONTEXT_LIMIT", error=str(exc))
        except UnsupportedOperation as exc:
            return finish("UNSUPPORTED_OPERATION", error=str(exc))
        except (InvalidCoreResult, RuntimeContractError, ValueError, TypeError, RuntimeError) as exc:
            return finish("ERROR", error=str(exc))
