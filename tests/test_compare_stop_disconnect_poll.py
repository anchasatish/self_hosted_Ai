from pathlib import Path

CHAT_ROUTES = Path(__file__).resolve().parents[1] / "routes" / "chat_routes.py"


def _source() -> str:
    return CHAT_ROUTES.read_text(encoding="utf-8")


def _chat_mode_block(src: str) -> str:
    start = src.index('elif chat_mode == "chat":')
    end = src.index('except (asyncio.CancelledError, GeneratorExit):', start)
    return src[start:end]


def _agent_mode_block(src: str) -> str:
    start = src.index("_agent_response_saved = False")
    end = src.index('except (asyncio.CancelledError, GeneratorExit):', start)
    return src[start:end]


def test_chat_mode_polls_disconnect_before_consuming_chunk():
    block = _chat_mode_block(_source())

    loop_start = block.index("async for chunk in stream_llm_with_fallback")
    poll = block.index("if await request.is_disconnected():", loop_start)
    brk = block.index("break", poll)
    chunk_check = block.index('if chunk.startswith("data: ")', loop_start)

    # The disconnect poll (and its break) must run before the chunk is
    # parsed/forwarded, otherwise we'd keep consuming (and re-yielding) one
    # more round-trip from the upstream model after the client is gone.
    assert loop_start < poll < brk < chunk_check


def test_agent_mode_polls_disconnect_before_consuming_chunk():
    block = _agent_mode_block(_source())

    loop_start = block.index("async for chunk in stream_agent_loop")
    poll = block.index("if await request.is_disconnected():", loop_start)
    brk = block.index("break", poll)
    chunk_check = block.index('if chunk.startswith("data: ")', loop_start)

    assert loop_start < poll < brk < chunk_check


def test_chat_mode_saves_partial_exactly_once_on_disconnect():
    block = _chat_mode_block(_source())

    init = block.index("_response_saved = False")
    mark_done = block.index("_response_saved = True")
    save_guard = block.index("if not _response_saved and full_response:")
    save_call = block.index('sess.add_message(ChatMessage("assistant", _stopped_content, metadata=_stopped_md))', save_guard)
    status_done = block.index('_stream_set(session, status="done")', save_guard)

    # _response_saved starts false, flips true only on a normally-completed
    # chunk, and the disconnect-poll save is gated on it still being false --
    # so a stream that finishes normally never re-saves via the poll branch,
    # and a stream that breaks early saves the partial exactly once.
    assert init < mark_done < save_guard < save_call < status_done


def test_agent_mode_saves_partial_exactly_once_on_disconnect():
    block = _agent_mode_block(_source())

    init = block.index("_agent_response_saved = False")
    mark_done = block.index("_agent_response_saved = True")
    save_guard = block.index("if not _agent_response_saved and full_response:")
    save_call = block.index('sess.add_message(ChatMessage("assistant", _stopped_content2, metadata=_stopped_md2))', save_guard)
    status_done = block.index('_stream_set(session, status="done")', save_guard)

    assert init < mark_done < save_guard < save_call < status_done


def test_disconnect_poll_save_is_distinct_from_cancelled_error_handler():
    src = _source()

    # The poll-triggered save (a normal `break`, no exception) and the
    # CancelledError/GeneratorExit handler save are mutually exclusive --
    # `break` exits the loop without raising, so the except block below
    # never runs for that path, and vice versa. Each path logs under a
    # distinguishable message so the two saves can be told apart at runtime.
    assert "Client disconnected mid-stream (chat mode, disconnect poll) for session %s" in src
    assert "Client disconnected mid-stream (chat mode) for session %s" in src
    assert "Client disconnected mid-stream (agent mode, disconnect poll) for session %s" in src
    assert "Client disconnected mid-stream for session %s, saving partial response" in src


def test_normal_completion_marks_saved_flags_before_done_status():
    chat_block = _chat_mode_block(_source())
    agent_block = _agent_mode_block(_source())

    # On a normally-completed chunk (the `[DONE]` / final-metrics branch that
    # persists the assistant message), the saved flag must flip to True
    # *before* the disconnect-poll fallback could ever see it as False --
    # i.e. completed streams are unaffected by the new poll/save logic.
    chat_save_idx = chat_block.index("_saved_id = save_assistant_response(")
    chat_mark_idx = chat_block.index("_response_saved = True")
    assert chat_save_idx < chat_mark_idx

    agent_save_idx = agent_block.index("extract_skills=user_requested_agent")
    agent_mark_idx = agent_block.index("_agent_response_saved = True")
    assert agent_save_idx < agent_mark_idx
