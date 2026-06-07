"""Behavioral cross-owner isolation tests for Projects.

Unlike test_projects.py (source/AST inspection), these tests actually execute
the code paths with fake DB rows belonging to different owners and assert that
cross-owner data never reaches the LLM context, the API response, or the
synthesis prompt.

Security invariants under test:

  1. build_chat_context() must not inject another owner's project instructions
     or pinned-document content into a session's LLM context — even when the
     session's project_id happens to collide with another owner's project id.

  2. Pinned documents belonging to a different owner than the project/session
     must not be injected into context or returned by list_project_documents.

  3. Session assignment/removal (add_session_to_project /
     remove_session_from_project) must not let one owner attach or detach
     another owner's sessions.

  4. /projects/{id}/synthesize must only read sessions (and therefore only
     messages) belonging to the requesting owner.
"""

import importlib
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest


# ---------------------------------------------------------------------------
# Lightweight DB stubs — simulate SQLAlchemy filter/first/all against an
# in-memory list of fake rows, enforcing equality predicates for real so a
# cross-owner row is actually excluded (not just "a filter was attempted").
# ---------------------------------------------------------------------------

class _Eq:
    """Sentinel produced by FakeColumn.__eq__, consumed by FakeQuery.filter."""
    def __init__(self, attr, value):
        self.attr = attr
        self.value = value

    def matches(self, row):
        return getattr(row, self.attr, None) == self.value


class FakeColumn:
    def __init__(self, attr):
        self.attr = attr

    def __eq__(self, other):
        return _Eq(self.attr, other)

    def desc(self):
        return self

    def asc(self):
        return self


def _make_model(name, attrs):
    """Build a class whose declared attrs are FakeColumns (for `Model.attr == x`)."""
    return type(name, (), {a: FakeColumn(a) for a in attrs})


class FakeQuery:
    def __init__(self, rows):
        self._rows = list(rows)

    def filter(self, *clauses):
        rows = self._rows
        for c in clauses:
            if isinstance(c, _Eq):
                rows = [r for r in rows if c.matches(r)]
            elif isinstance(c, bool):
                rows = rows if c else []
            # in_(...) and other unsupported clauses are ignored — callers that
            # need them pre-filter via id membership in the fixture itself.
        return FakeQuery(rows)

    def order_by(self, *_a, **_kw):
        return self

    def limit(self, n):
        return FakeQuery(self._rows[:n])

    def all(self):
        return list(self._rows)

    def first(self):
        return self._rows[0] if self._rows else None


class FakeDBSession:
    """Stands in for the SQLAlchemy Session returned by SessionLocal()."""
    def __init__(self, tables):
        self._tables = tables  # {model_name: [rows]}

    def query(self, model):
        return FakeQuery(self._tables.get(model.__name__, []))

    def add(self, _row):
        pass

    def commit(self):
        pass

    def refresh(self, _row):
        pass

    def delete(self, _row):
        pass

    def close(self):
        pass


def row(**kw):
    return SimpleNamespace(**kw)


# ---------------------------------------------------------------------------
# Fixture: import chat_helpers with heavy collaborators stubbed, mirroring
# test_review_regressions.test_build_chat_context_incognito_does_not_duplicate_current_user_message
# ---------------------------------------------------------------------------

@pytest.fixture
def chat_helpers(monkeypatch):
    for mod_name in [
        "starlette.middleware",
        "starlette.middleware.base",
        "core.models",
        "routes.prefs_routes",
        "routes.research_routes",
        "src.llm_core",
        "src.context_compactor",
        "src.model_context",
        "src.auth_helpers",
    ]:
        if mod_name not in sys.modules:
            monkeypatch.setitem(sys.modules, mod_name, MagicMock())

    monkeypatch.delitem(sys.modules, "routes.chat_helpers", raising=False)
    ch = importlib.import_module("routes.chat_helpers")

    async def fake_preprocess(chat_handler, message, att_ids, sess, **kwargs):
        return ch.PreprocessedMessage(
            enhanced_message=message,
            user_content=message,
            text_for_context=message,
            youtube_transcripts=[],
            attachment_meta=[],
        )

    def fake_extract_preset(chat_handler, preset_id):
        return ch.PresetInfo(temperature=0.7, max_tokens=1024, system_prompt=None, character_name=None)

    def fake_add_user_message(sess, chat_handler, preprocessed, incognito=False):
        sess.messages.append({"role": "user", "content": preprocessed.user_content})

    monkeypatch.setattr(ch, "preprocess", fake_preprocess)
    monkeypatch.setattr(ch, "extract_preset", fake_extract_preset)
    monkeypatch.setattr(ch, "add_user_message", fake_add_user_message)
    monkeypatch.setattr(ch, "load_prefs_for_user", lambda user: {})
    monkeypatch.setattr(ch, "get_current_user", lambda request: "alice")
    monkeypatch.setattr(ch, "normalize_model_id", lambda endpoint_url, model: None)

    async def fake_maybe_compact(sess, endpoint_url, model, messages, headers):
        return messages, 123, False
    monkeypatch.setattr(ch, "maybe_compact", fake_maybe_compact)
    monkeypatch.setattr(ch, "trim_for_context", lambda messages, context_length: messages)

    return ch


def _patch_project_db(monkeypatch, ch, projects, project_documents, documents):
    """Point chat_helpers.SessionLocal at a FakeDBSession seeded with rows.

    Also stubs core.database's Project/ProjectDocument/Document so the
    function's inline `from core.database import ...` resolves to our fakes
    with matching __name__ for FakeDBSession.query() lookups.
    """
    ProjectModel = _make_model("Project", ["id", "owner", "archived", "instructions", "name"])
    ProjectDocument = _make_model("ProjectDocument", ["project_id", "document_id"])
    DocModel = _make_model("Document", ["id", "owner"])

    fake_core_db = MagicMock()
    fake_core_db.Project = ProjectModel
    fake_core_db.ProjectDocument = ProjectDocument
    fake_core_db.Document = DocModel
    monkeypatch.setitem(sys.modules, "core.database", fake_core_db)

    tables = {
        "Project": projects,
        "ProjectDocument": project_documents,
        "Document": documents,
    }
    monkeypatch.setattr(ch, "SessionLocal", lambda: FakeDBSession(tables))
    return ProjectModel, ProjectDocument, DocModel


async def _run_build_chat_context(ch, sess, message="hello"):
    request = SimpleNamespace()
    chat_handler = SimpleNamespace()
    chat_processor = SimpleNamespace(build_context_preface=lambda **kwargs: ([], [], []))

    return await ch.build_chat_context(
        sess=sess,
        request=request,
        chat_handler=chat_handler,
        chat_processor=chat_processor,
        message=message,
        session_id=sess.id,
    )


def _make_sess(owner, project_id):
    sess = SimpleNamespace(
        id="s1",
        owner=owner,
        project_id=project_id,
        endpoint_url="http://localhost:8000/v1",
        model="test-model",
        headers={},
        messages=[],
        get_context_messages=lambda: list(sess.messages),
    )
    return sess


# ---------------------------------------------------------------------------
# 1. Cross-owner project instructions must never be injected
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_cross_owner_project_instructions_not_injected(monkeypatch, chat_helpers):
    ch = chat_helpers
    # alice's session references project "shared-id" — but that project record
    # is owned by bob. The old code matched on id+archived only, so it would
    # have leaked bob's instructions into alice's context.
    projects = [row(id="shared-id", owner="bob", archived=False,
                    instructions="BOB SECRET INSTRUCTIONS", name="Bob's Project")]
    _patch_project_db(monkeypatch, ch, projects, [], [])

    sess = _make_sess(owner="alice", project_id="shared-id")
    ctx = await _run_build_chat_context(ch, sess)

    leaked = [m for m in ctx.messages if "BOB SECRET INSTRUCTIONS" in str(m.get("content", ""))]
    assert not leaked, f"Cross-owner project instructions leaked into context: {leaked}"


@pytest.mark.asyncio
async def test_same_owner_project_instructions_are_injected(monkeypatch, chat_helpers):
    """Sanity check — the fix must not also break the legitimate same-owner path."""
    ch = chat_helpers
    projects = [row(id="proj-1", owner="alice", archived=False,
                    instructions="ALICE INSTRUCTIONS", name="Alice's Project")]
    _patch_project_db(monkeypatch, ch, projects, [], [])

    sess = _make_sess(owner="alice", project_id="proj-1")
    ctx = await _run_build_chat_context(ch, sess)

    found = [m for m in ctx.messages if "ALICE INSTRUCTIONS" in str(m.get("content", ""))]
    assert found, "Same-owner project instructions should still be injected"


# ---------------------------------------------------------------------------
# 2. Cross-owner pinned documents must never be injected
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_cross_owner_pinned_document_not_injected(monkeypatch, chat_helpers):
    ch = chat_helpers
    projects = [row(id="proj-1", owner="alice", archived=False, instructions="", name="Alice's Project")]
    project_documents = [row(project_id="proj-1", document_id="doc-bob")]
    # The pinned document_id resolves to a row owned by bob (e.g. stale pin,
    # id collision, or a bug upstream in the pin endpoint).
    documents = [row(id="doc-bob", owner="bob", title="Bob's doc",
                     current_content="BOB DOCUMENT SECRET")]
    _patch_project_db(monkeypatch, ch, projects, project_documents, documents)

    sess = _make_sess(owner="alice", project_id="proj-1")
    ctx = await _run_build_chat_context(ch, sess)

    leaked = [m for m in ctx.messages if "BOB DOCUMENT SECRET" in str(m.get("content", ""))]
    assert not leaked, f"Cross-owner pinned document content leaked into context: {leaked}"


@pytest.mark.asyncio
async def test_same_owner_pinned_document_is_injected(monkeypatch, chat_helpers):
    ch = chat_helpers
    projects = [row(id="proj-1", owner="alice", archived=False, instructions="", name="Alice's Project")]
    project_documents = [row(project_id="proj-1", document_id="doc-alice")]
    documents = [row(id="doc-alice", owner="alice", title="Alice's doc",
                     current_content="ALICE DOCUMENT CONTENT")]
    _patch_project_db(monkeypatch, ch, projects, project_documents, documents)

    sess = _make_sess(owner="alice", project_id="proj-1")
    ctx = await _run_build_chat_context(ch, sess)

    found = [m for m in ctx.messages if "ALICE DOCUMENT CONTENT" in str(m.get("content", ""))]
    assert found, "Same-owner pinned document should still be injected"


# ---------------------------------------------------------------------------
# 3 & 4. Session assignment/removal ownership and synthesis scoping
#        (route-level, exercised by calling the registered handlers directly)
#
# NOTE: this environment has an incompatible fastapi/starlette pairing
# (`Router.__init__() got an unexpected keyword argument 'on_startup'`) that
# makes bare `APIRouter()` — and therefore `TestClient` — unusable here; the
# same failure hits the already-merged tests/test_cleanup_owner_scope.py route
# tests. We sidestep it by stubbing APIRouter with a recorder that captures
# the decorated handlers by (method, path), then call those handlers directly
# with a fake Request. This still exercises the real route bodies end to end.
# ---------------------------------------------------------------------------

class _FakeAPIRouter:
    def __init__(self, *_a, **_kw):
        self.handlers = {}

    def _register(self, method, path):
        def decorator(fn):
            self.handlers[(method, path)] = fn
            return fn
        return decorator

    def get(self, path, **_kw):
        return self._register("GET", path)

    def post(self, path, **_kw):
        return self._register("POST", path)

    def patch(self, path, **_kw):
        return self._register("PATCH", path)

    def delete(self, path, **_kw):
        return self._register("DELETE", path)


def _http_exception_status(exc_or_result):
    from fastapi import HTTPException
    if isinstance(exc_or_result, HTTPException):
        return exc_or_result.status_code
    return None


@pytest.fixture
def project_routes(monkeypatch):
    """Import project_routes with APIRouter stubbed; return (module, router, request_factory)."""
    monkeypatch.delitem(sys.modules, "routes.project_routes", raising=False)

    import routes.project_routes as _probe  # noqa: F401  (ensure real module loads first for symbol availability)
    monkeypatch.delitem(sys.modules, "routes.project_routes", raising=False)
    monkeypatch.setattr("fastapi.APIRouter", _FakeAPIRouter)

    pr = importlib.import_module("routes.project_routes")
    return pr


def _wire(monkeypatch, pr, owner, projects, sessions, project_documents=None, documents=None, chat_messages=None):
    ProjectModel = _make_model("Project", ["id", "owner", "archived", "instructions", "name", "description"])
    DbSession = _make_model("Session", ["id", "owner", "project_id", "archived"])
    ProjectDocument = _make_model("ProjectDocument", ["project_id", "document_id"])
    DocModel = _make_model("Document", ["id", "owner"])
    DbChatMessage = _make_model("ChatMessage", ["session_id", "role", "content", "timestamp"])

    tables = {
        "Project": projects,
        "Session": sessions,
        "ProjectDocument": project_documents or [],
        "Document": documents or [],
        "ChatMessage": chat_messages or [],
    }

    monkeypatch.setattr(pr, "ProjectModel", ProjectModel, raising=False)
    monkeypatch.setattr(pr, "DbSession", DbSession, raising=False)
    monkeypatch.setattr(pr, "DocModel", DocModel, raising=False)
    monkeypatch.setattr(pr, "DbChatMessage", DbChatMessage, raising=False)
    monkeypatch.setattr(pr, "SessionLocal", lambda: FakeDBSession(tables))
    monkeypatch.setattr(pr, "get_current_user", lambda request: owner)
    return tables


def _build_router(pr, session_manager=None):
    router = pr.setup_project_routes(session_manager or MagicMock())
    assert isinstance(router, _FakeAPIRouter), "APIRouter stub was not used — check the monkeypatch target"
    return router


# --- 3. add/remove session ownership ---------------------------------------

def test_cannot_assign_other_owners_session_to_own_project(monkeypatch, project_routes):
    """alice must not be able to attach bob's session to her project."""
    pr = project_routes
    projects = [row(id="proj-alice", owner="alice", archived=False, instructions="", name="P", description="")]
    sessions = [row(id="sess-bob", owner="bob", project_id=None, archived=False)]
    _wire(monkeypatch, pr, "alice", projects, sessions)
    router = _build_router(pr)

    handler = router.handlers[("POST", "/projects/{project_id}/sessions/{session_id}")]
    with pytest.raises(Exception) as exc_info:
        handler(SimpleNamespace(), "proj-alice", "sess-bob")

    assert _http_exception_status(exc_info.value) == 404
    assert sessions[0].project_id is None, "bob's session must not be reassigned by alice"


def test_can_assign_own_session_to_own_project(monkeypatch, project_routes):
    pr = project_routes
    projects = [row(id="proj-alice", owner="alice", archived=False, instructions="", name="P", description="")]
    sessions = [row(id="sess-alice", owner="alice", project_id=None, archived=False)]
    _wire(monkeypatch, pr, "alice", projects, sessions)
    router = _build_router(pr)

    handler = router.handlers[("POST", "/projects/{project_id}/sessions/{session_id}")]
    result = handler(SimpleNamespace(), "proj-alice", "sess-alice")

    assert result["ok"] is True
    assert sessions[0].project_id == "proj-alice"


def test_cannot_remove_other_owners_session_from_project(monkeypatch, project_routes):
    """bob must not be able to detach alice's session via her project id."""
    pr = project_routes
    projects = [
        row(id="proj-alice", owner="alice", archived=False, instructions="", name="P", description=""),
        row(id="proj-bob", owner="bob", archived=False, instructions="", name="P2", description=""),
    ]
    sessions = [row(id="sess-alice", owner="alice", project_id="proj-alice", archived=False)]
    _wire(monkeypatch, pr, "bob", projects, sessions)
    router = _build_router(pr)

    handler = router.handlers[("DELETE", "/projects/{project_id}/sessions/{session_id}")]
    with pytest.raises(Exception) as exc_info:
        handler(SimpleNamespace(), "proj-alice", "sess-alice")

    assert _http_exception_status(exc_info.value) == 404
    assert sessions[0].project_id == "proj-alice", "alice's session must remain assigned"


def test_can_remove_own_session_from_own_project(monkeypatch, project_routes):
    pr = project_routes
    projects = [row(id="proj-alice", owner="alice", archived=False, instructions="", name="P", description="")]
    sessions = [row(id="sess-alice", owner="alice", project_id="proj-alice", archived=False)]
    _wire(monkeypatch, pr, "alice", projects, sessions)
    router = _build_router(pr)

    handler = router.handlers[("DELETE", "/projects/{project_id}/sessions/{session_id}")]
    result = handler(SimpleNamespace(), "proj-alice", "sess-alice")

    assert result["ok"] is True
    assert sessions[0].project_id is None


# --- 4. synthesis only reads the requesting owner's sessions ---------------

@pytest.mark.asyncio
async def test_synthesize_only_reads_requesting_owners_sessions(monkeypatch, project_routes):
    """Synthesis for alice's project must not pull in bob's sessions/messages
    even if they were (incorrectly) linked to the same project_id."""
    pr = project_routes
    projects = [row(id="proj-alice", owner="alice", archived=False, instructions="", name="P", description="")]
    # Data-anomaly fixture: two owners' sessions share one project_id.
    sessions = [
        row(id="sess-alice", owner="alice", project_id="proj-alice", archived=False, name="Alice Chat"),
        row(id="sess-bob", owner="bob", project_id="proj-alice", archived=False, name="Bob Chat"),
    ]
    chat_messages = [
        row(session_id="sess-alice", role="user", content="alice message", timestamp=1),
        row(session_id="sess-bob", role="user", content="BOB PRIVATE MESSAGE", timestamp=1),
    ]
    _wire(monkeypatch, pr, "alice", projects, sessions, chat_messages=chat_messages)

    captured = {}

    async def fake_llm_call_async(ep_url, ep_model, messages, **kwargs):
        captured["messages"] = messages
        return "synthesis result"

    import src.endpoint_resolver as endpoint_resolver
    import src.llm_core as llm_core
    monkeypatch.setattr(llm_core, "llm_call_async", fake_llm_call_async)
    monkeypatch.setattr(endpoint_resolver, "resolve_endpoint", lambda kind, owner=None: ("http://ep", "model", {}))

    router = _build_router(pr)
    handler = router.handlers[("POST", "/projects/{project_id}/synthesize")]
    await handler(SimpleNamespace(), "proj-alice")

    combined = " ".join(m["content"] for m in captured.get("messages", []))
    assert "BOB PRIVATE MESSAGE" not in combined, (
        "synthesize_memories must not read another owner's session messages "
        f"into the synthesis prompt: {combined}"
    )
    assert "alice message" in combined
