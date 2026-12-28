"""Environment Builder: an owner-only Claude agent that works in the project folders.

The owner chooses a password once on the website; the browser then keeps a
long-lived sign-in token. The agent (Claude Opus 5.5 with the bash and text
editor tools) runs on this PC, directly in the live project folders, and every
run is preceded by an automatic snapshot in a separate backup repository, so
any change can be restored from the website.

Setting the first password is only possible while the file ``allow-setup``
exists in the state directory (created from the PC); setting the password
removes it. Delete ``auth.json`` and create ``allow-setup`` to reset.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import re
import secrets
import select
import signal
import subprocess
import threading
import time
import uuid
from collections import defaultdict, deque
from pathlib import Path
from typing import Dict, List, Optional

import anthropic
from fastapi import APIRouter, Header, HTTPException, Request
from pydantic import BaseModel, Field


router = APIRouter(prefix="/api/builder", tags=["builder"])

BACKEND_ROOT = Path(__file__).resolve().parent
FRONTEND_ROOT = Path(os.environ.get("MUJOCOWEB_FRONTEND_ROOT", "/home/paul/WebstormProjects/mujocoweb"))
STATE_DIR = Path(os.environ.get("BUILDER_STATE_DIR", str(Path.home() / ".local/share/mujocoweb-builder")))
AUTH_FILE = STATE_DIR / "auth.json"
SETUP_FILE = STATE_DIR / "allow-setup"
SESSION_DIR = STATE_DIR / "sessions"
BACKUP_DIR = STATE_DIR / "backups"

MODEL = os.environ.get("BUILDER_MODEL", "claude-opus-5-5")
EFFORT = os.environ.get("BUILDER_EFFORT", "high")
MAX_STEPS = 200  # model calls per run
COMMAND_TIMEOUT = 1_800  # seconds; Isaac Lab tests can take many minutes
MAX_TOOL_OUTPUT = 30_000  # characters returned to the model per tool call
# Opus 5.5 prices in $ per million tokens: input, output, cache read, cache write (5 min).
PRICES = (4.0, 20.0, 0.20, 5.0)

# Folders backed up before every run, with what is left out of the backup.
BACKUP_TARGETS = {
    "backend": (BACKEND_ROOT, ["logs/", "outputs/", "__pycache__/", "*.pyc", ".env", ".env.*", "!.env.example"]),
    "frontend": (FRONTEND_ROOT, ["node_modules/", "dist/", ".vercel/", ".aws/", ".env", ".env.*", "cloudflared-linux-amd64*"]),
}
# Folders the projects' own .gitignore files skip but that must be backed up anyway.
FORCED_BACKUP_PATHS = {"backend": ["web_training_runs", "web_demos"], "frontend": []}
# Secrets the agent's shell does not need.
HIDDEN_ENV = ("ANTHROPIC_API_KEY", "OPENAI_API_KEY", "EDITOR_TOKEN", "ANTHROPIC_ADMIN_KEY")

STATE_DIR.mkdir(parents=True, exist_ok=True)
SESSION_DIR.mkdir(parents=True, exist_ok=True)
BACKUP_DIR.mkdir(parents=True, exist_ok=True)
os.chmod(STATE_DIR, 0o700)

state_lock = threading.Lock()
login_attempts: Dict[str, deque] = defaultdict(deque)


# ---------------------------------------------------------------------------
# Password and sign-in

def _hash_password(password: str, salt: bytes) -> str:
    return hashlib.scrypt(password.encode("utf-8"), salt=salt, n=2 ** 14, r=8, p=1).hex()


def _token_hash(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def _read_auth() -> Optional[dict]:
    try:
        return json.loads(AUTH_FILE.read_text())
    except (OSError, ValueError):
        return None


def _write_auth(data: dict) -> None:
    tmp = AUTH_FILE.with_suffix(".tmp")
    tmp.write_text(json.dumps(data))
    os.chmod(tmp, 0o600)
    tmp.replace(AUTH_FILE)


def _new_token(auth: dict) -> str:
    token = secrets.token_urlsafe(32)
    auth.setdefault("tokens", []).append(_token_hash(token))
    auth["tokens"] = auth["tokens"][-20:]
    return token


def _authorized(authorization: Optional[str]) -> bool:
    auth = _read_auth()
    if not auth or not authorization or not authorization.startswith("Bearer "):
        return False
    supplied = _token_hash(authorization[7:])
    return any(hmac.compare_digest(supplied, known) for known in auth.get("tokens", []))


def _require_owner(authorization: Optional[str]) -> None:
    if not _authorized(authorization):
        raise HTTPException(status_code=401, detail="Please sign in to the Builder.")


def _client_id(request: Request) -> str:
    forwarded = request.headers.get("cf-connecting-ip") or request.headers.get("x-forwarded-for", "").split(",", 1)[0].strip()
    return forwarded or (request.client.host if request.client else "unknown")


def _limit_login(request: Request) -> None:
    now = time.monotonic()
    with state_lock:
        attempts = login_attempts[_client_id(request)]
        while attempts and attempts[0] < now - 600:
            attempts.popleft()
        if len(attempts) >= 10:
            raise HTTPException(status_code=429, detail="Too many attempts. Please wait a few minutes.")
        attempts.append(now)


class PasswordRequest(BaseModel):
    password: str = Field(min_length=1, max_length=200)


@router.get("/status")
def builder_status(authorization: Optional[str] = Header(default=None)) -> dict:
    auth = _read_auth()
    return {
        "configured": bool(auth),
        "setup_open": not auth and SETUP_FILE.exists(),
        "signed_in": _authorized(authorization),
        "claude_ready": bool(os.environ.get("ANTHROPIC_API_KEY")),
        "running": _running_session_id(),
    }


@router.post("/setup")
def setup_password(body: PasswordRequest, request: Request) -> dict:
    _limit_login(request)
    with state_lock:
        if _read_auth() or not SETUP_FILE.exists():
            raise HTTPException(status_code=403, detail="A password has already been set.")
        if len(body.password) < 8:
            raise HTTPException(status_code=400, detail="Please use at least 8 characters.")
        salt = secrets.token_bytes(16)
        auth = {"salt": salt.hex(), "hash": _hash_password(body.password, salt), "tokens": []}
        token = _new_token(auth)
        _write_auth(auth)
        if SETUP_FILE.exists():
            SETUP_FILE.unlink()
    return {"token": token}


@router.post("/login")
def login(body: PasswordRequest, request: Request) -> dict:
    _limit_login(request)
    with state_lock:
        auth = _read_auth()
        if not auth:
            raise HTTPException(status_code=403, detail="No password has been set yet.")
        expected = auth["hash"]
        if not hmac.compare_digest(_hash_password(body.password, bytes.fromhex(auth["salt"])), expected):
            time.sleep(1.0)
            raise HTTPException(status_code=401, detail="That password is not correct.")
        token = _new_token(auth)
        _write_auth(auth)
    return {"token": token}


@router.post("/logout")
def logout(authorization: Optional[str] = Header(default=None)) -> dict:
    if authorization and authorization.startswith("Bearer "):
        with state_lock:
            auth = _read_auth()
            if auth:
                supplied = _token_hash(authorization[7:])
                auth["tokens"] = [known for known in auth.get("tokens", []) if not hmac.compare_digest(known, supplied)]
                _write_auth(auth)
    return {"signed_out": True}


# ---------------------------------------------------------------------------
# Backups: a separate git repository per project folder, so the projects' own
# git history and uncommitted work stay untouched.

def _backup_git(name: str, *args: str, check: bool = True) -> subprocess.CompletedProcess:
    root, _ = BACKUP_TARGETS[name]
    git_dir = BACKUP_DIR / f"{name}.git"
    return subprocess.run(
        ["git", f"--git-dir={git_dir}", f"--work-tree={root}", *args],
        cwd=str(root), stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=900, check=check,
    )


def _ensure_backup_repo(name: str) -> None:
    git_dir = BACKUP_DIR / f"{name}.git"
    if git_dir.exists():
        return
    subprocess.run(["git", "init", "--bare", "-q", str(git_dir)], check=True)
    _, excludes = BACKUP_TARGETS[name]
    (git_dir / "info").mkdir(exist_ok=True)
    (git_dir / "info" / "exclude").write_text("\n".join(excludes) + "\n")
    _backup_git(name, "config", "user.name", "Environment Builder")
    _backup_git(name, "config", "user.email", "builder@localhost")
    _backup_git(name, "config", "core.bigFileThreshold", "20m")


def create_snapshot(label: str) -> List[dict]:
    """Record the current state of both project folders; returns one entry per folder that changed."""
    created = []
    for name in BACKUP_TARGETS:
        _ensure_backup_repo(name)
        # Nested repositories (e.g. a submodule checkout) are stored as plain files.
        _backup_git(name, "add", "-A", "--ignore-errors", ".", check=False)
        root, _ = BACKUP_TARGETS[name]
        forced = [path for path in FORCED_BACKUP_PATHS.get(name, []) if (root / path).exists()]
        if forced:
            _backup_git(name, "add", "-A", "-f", "--ignore-errors", *forced, check=False)
        has_head = _backup_git(name, "rev-parse", "--verify", "HEAD", check=False).returncode == 0
        if has_head and _backup_git(name, "diff", "--cached", "--quiet", check=False).returncode == 0:
            continue
        _backup_git(name, "commit", "-q", "-m", label[:200])
        commit = _backup_git(name, "rev-parse", "HEAD").stdout.strip()
        created.append({"folder": name, "commit": commit})
    return created


def list_snapshots(limit: int = 40) -> List[dict]:
    snapshots = []
    for name in BACKUP_TARGETS:
        if not (BACKUP_DIR / f"{name}.git").exists():
            continue
        log = _backup_git(name, "log", f"-{limit}", "--format=%H%x09%ct%x09%s", check=False).stdout
        for line in log.splitlines():
            commit, stamp, label = line.split("\t", 2)
            snapshots.append({"folder": name, "commit": commit, "time": int(stamp), "label": label})
    snapshots.sort(key=lambda item: item["time"], reverse=True)
    return snapshots[:limit]


class SnapshotRequest(BaseModel):
    label: str = Field(default="Manual snapshot", max_length=200)


class RestoreRequest(BaseModel):
    folder: str = Field(pattern=r"^(backend|frontend)$")
    commit: str = Field(pattern=r"^[0-9a-f]{40}$")


@router.get("/snapshots")
def get_snapshots(authorization: Optional[str] = Header(default=None)) -> dict:
    _require_owner(authorization)
    return {"snapshots": list_snapshots()}


@router.post("/snapshots")
def post_snapshot(body: SnapshotRequest, authorization: Optional[str] = Header(default=None)) -> dict:
    _require_owner(authorization)
    with run_lock:
        created = create_snapshot(body.label or "Manual snapshot")
    return {"created": created, "snapshots": list_snapshots()}


@router.post("/snapshots/restore")
def restore_snapshot(body: RestoreRequest, authorization: Optional[str] = Header(default=None)) -> dict:
    """Bring the folder's files back to a snapshot. Files created later are kept; the current state is saved first."""
    _require_owner(authorization)
    if _running_session_id():
        raise HTTPException(status_code=409, detail="Please stop the running Builder task first.")
    with run_lock:
        if _backup_git(body.folder, "cat-file", "-e", f"{body.commit}^{{commit}}", check=False).returncode != 0:
            raise HTTPException(status_code=404, detail="Unknown snapshot.")
        create_snapshot("Before restoring an earlier snapshot")
        _backup_git(body.folder, "checkout", body.commit, "--", ".")
        _backup_git(body.folder, "reset", "-q")  # leave the backup index as it was
    return {"restored": body.folder, "commit": body.commit}


# ---------------------------------------------------------------------------
# Tools: a persistent bash shell and Anthropic's text editor tool

def _truncate(text: str) -> str:
    if len(text) <= MAX_TOOL_OUTPUT:
        return text
    half = MAX_TOOL_OUTPUT // 2
    return f"{text[:half]}\n\n[... {len(text) - MAX_TOOL_OUTPUT} characters omitted ...]\n\n{text[-half:]}"


class Shell:
    """One bash process per session, so cd, venvs and variables persist between commands."""

    def __init__(self) -> None:
        self.process: Optional[subprocess.Popen] = None

    def _start(self) -> None:
        env = {key: value for key, value in os.environ.items() if key not in HIDDEN_ENV}
        env["TERM"] = "dumb"
        env["PAGER"] = "cat"
        env["GIT_PAGER"] = "cat"
        self.process = subprocess.Popen(
            ["bash", "--noprofile", "--norc"], cwd=str(BACKEND_ROOT), env=env,
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            start_new_session=True, bufsize=0,
        )

    def close(self) -> None:
        if self.process and self.process.poll() is None:
            try:
                os.killpg(self.process.pid, signal.SIGKILL)
            except OSError:
                pass
        self.process = None

    def run(self, command: str, stop_event: threading.Event) -> str:
        if not self.process or self.process.poll() is not None:
            self._start()
        marker = f"__BUILDER_DONE_{uuid.uuid4().hex}__"
        assert self.process and self.process.stdin and self.process.stdout
        self.process.stdin.write(f"{command}\nprintf '\\n{marker}%s\\n' \"$?\"\n".encode("utf-8"))
        self.process.stdin.flush()
        output = b""
        deadline = time.monotonic() + COMMAND_TIMEOUT
        fd = self.process.stdout.fileno()
        while True:
            if stop_event.is_set():
                self.close()
                return _truncate(output.decode("utf-8", "replace")) + "\n[Stopped by the user; the shell was restarted.]"
            if time.monotonic() > deadline:
                self.close()
                return _truncate(output.decode("utf-8", "replace")) + f"\n[Timed out after {COMMAND_TIMEOUT} s; the shell was restarted.]"
            ready, _, _ = select.select([fd], [], [], 0.5)
            if not ready:
                continue
            chunk = os.read(fd, 65536)
            if not chunk:
                self.close()
                return _truncate(output.decode("utf-8", "replace")) + "\n[The shell exited; it will be restarted on the next command.]"
            output += chunk
            text = output.decode("utf-8", "replace")
            match = re.search(re.escape(marker) + r"(\d+)\n", text)
            if match:
                result = text[: match.start()].rstrip("\n")
                code = int(match.group(1))
                return _truncate(result) + ("" if code == 0 else f"\n[exit code {code}]")


def _edit_path(raw: str) -> Path:
    path = Path(raw).expanduser()
    if not path.is_absolute():
        path = BACKEND_ROOT / path
    return path


def text_editor(params: dict) -> str:
    command = params.get("command")
    path = _edit_path(str(params.get("path", "")))
    if command == "view":
        if path.is_dir():
            result = subprocess.run(
                ["find", str(path), "-maxdepth", "2", "-not", "-path", "*/.git*", "-not", "-path", "*/node_modules*"],
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=30,
            )
            return _truncate(result.stdout)
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
        start, end = 1, len(lines)
        view_range = params.get("view_range")
        if isinstance(view_range, list) and len(view_range) == 2:
            start = max(1, int(view_range[0]))
            end = len(lines) if int(view_range[1]) == -1 else min(len(lines), int(view_range[1]))
        return _truncate("\n".join(f"{number}\t{lines[number - 1]}" for number in range(start, end + 1)))
    if command == "create":
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(str(params.get("file_text", "")), encoding="utf-8")
        return f"Created {path}"
    if command == "str_replace":
        content = path.read_text(encoding="utf-8")
        old, new = str(params.get("old_str", "")), str(params.get("new_str", ""))
        count = content.count(old) if old else 0
        if count != 1:
            return f"Error: old_str must occur exactly once in {path}, found {count} times."
        path.write_text(content.replace(old, new, 1), encoding="utf-8")
        return f"Edited {path}"
    if command == "insert":
        lines = path.read_text(encoding="utf-8").splitlines(keepends=True)
        line = int(params.get("insert_line", 0))
        if line < 0 or line > len(lines):
            return f"Error: insert_line must be between 0 and {len(lines)}."
        text = str(params.get("insert_text", params.get("new_str", "")))
        if text and not text.endswith("\n"):
            text += "\n"
        lines.insert(line, text)
        path.write_text("".join(lines), encoding="utf-8")
        return f"Inserted text after line {line} of {path}"
    return f"Error: unknown command {command!r}."


TOOLS = [
    {"type": "bash_20250124", "name": "bash"},
    {"type": "text_editor_20250728", "name": "str_replace_based_edit_tool", "max_characters": MAX_TOOL_OUTPUT},
]

SYSTEM_PROMPT = f"""You are the Environment Builder of mujocoweb, a robotics simulation website. You work for its owner, Paul, who talks to you through the website, often in German. Reply in the language he writes in. He is not necessarily reading code: keep messages short, friendly and concrete, and end every task with a brief summary of what you changed, how you tested it, and what he can now try on the website.

You run on Paul's Ubuntu PC (RTX 3060, 12 GB) with a bash shell and a file editor, directly in the live project folders:
- Backend (FastAPI, MuJoCo/DAPG and Isaac Lab tasks): {BACKEND_ROOT} (git remote: mujocoweb_backend). Your shell starts here. Every task is one entry of the catalog in task_catalog.py: a new isaac_<id>_task.py plus tasks/<id>.json (fields are documented at the top of task_catalog.py; set train_env and experiment when it has a learning objective) makes it appear by itself on the website's board, in the live simulation, in training on this PC and on RunPod, and in the code editor. Never add task ids to lists in other files. Read CELL_LAB.md and the existing isaac_*_task.py / isaac_*_controller.py / test_*.py files before adding something similar.
- Frontend (Vite/TypeScript, served by Vercel at https://mujocoweb.vercel.app): {FRONTEND_ROOT}. the task selector fills itself from the backend's task catalog; SIMULATION_SCOPE.md describes the simulation files.
- Python: Isaac Lab uses /home/paul/miniconda3/envs/env_isaaclab1/bin/python (Isaac Lab in /home/paul/IsaacLab); the web backend uses /home/paul/miniconda3/envs/dapg38/bin/python (Python 3.8).
- Paul's 3D model library: /home/paul/Desktop/3Dmodels (read-only source models; do not modify originals).
- Services (systemd --user): mujocoweb-isaac.service (the Isaac Lab web viewer; you may restart it), mujocoweb-quick-tunnel.service, and mujocoweb-backend.service. Never restart or stop mujocoweb-backend.service yourself: you run inside it. If backend code changed (server.py, training_api.py, isaac_web_worker.py, ...), say so at the end; the website has a button for Paul to restart it.

Working rules (Paul's standing wishes):
- Never overwrite or delete working environments, tasks, policies or checkpoints. Build new environments as new, additional files and task keys, reusing proven assets and controllers.
- Test for real before saying something works: run the relevant test headless on the GPU (e.g. `/home/paul/miniconda3/envs/env_isaaclab1/bin/python -u test_xyz.py --headless --device cuda:0`) and check explicit PASS markers and assertions. Isaac Sim can hang on shutdown or return misleading exit codes, so judge by the markers. Long commands: prefer `timeout` and log files.
- Say clearly whether something is controlled by a neural policy, by image-based perception, or by scripted / IK control.
- Keep changes focused on the request. Do not commit unrelated local changes (both repositories have some); stage only the files of your change.
- When Paul wants a result on the website, commit and push the relevant files in both repositories (he has given permission); Vercel deploys the frontend automatically.
- Never read, print or copy secrets: .env files, ~/.aws, ~/.ssh, ~/.config/gh, ~/.claude, credentials, API keys.
- A snapshot of both folders is taken automatically before each of your tasks, and Paul can restore any snapshot from the website.
"""


# ---------------------------------------------------------------------------
# Sessions and the agent loop

run_lock = threading.Lock()
sessions: Dict[str, dict] = {}
sessions_lock = threading.Lock()


def _session_path(session_id: str) -> Path:
    return SESSION_DIR / f"{session_id}.json"


def _save_session(session: dict) -> None:
    data = {key: value for key, value in session.items() if not key.startswith("_")}
    tmp = _session_path(session["id"]).with_suffix(".tmp")
    tmp.write_text(json.dumps(data))
    tmp.replace(_session_path(session["id"]))


def _load_session(session_id: str) -> dict:
    if not re.fullmatch(r"[0-9a-f]{32}", session_id):
        raise HTTPException(status_code=404, detail="Unknown session.")
    with sessions_lock:
        if session_id in sessions:
            return sessions[session_id]
        try:
            session = json.loads(_session_path(session_id).read_text())
        except (OSError, ValueError):
            raise HTTPException(status_code=404, detail="Unknown session.")
        session["running"] = False
        sessions[session_id] = session
        return session


def _running_session_id() -> Optional[str]:
    with sessions_lock:
        for session in sessions.values():
            if session.get("running"):
                return session["id"]
    return None


def _event(session: dict, kind: str, **data) -> None:
    session["events"].append({"n": len(session["events"]), "type": kind, "time": time.time(), **data})


def _block_dict(block) -> dict:
    return block.model_dump(exclude_none=True) if hasattr(block, "model_dump") else dict(block)


def _cost(usage) -> float:
    cache_read = getattr(usage, "cache_read_input_tokens", 0) or 0
    cache_write = getattr(usage, "cache_creation_input_tokens", 0) or 0
    return (
        usage.input_tokens * PRICES[0] + usage.output_tokens * PRICES[1]
        + cache_read * PRICES[2] + cache_write * PRICES[3]
    ) / 1_000_000


def _run_agent(session: dict, prompt: str) -> None:
    stop_event: threading.Event = session["_stop"]
    shell = Shell()
    client = anthropic.Anthropic(timeout=900.0)
    try:
        with run_lock:
            _event(session, "status", text="Saving a snapshot of both project folders…")
            try:
                created = create_snapshot(f"Before Builder task: {prompt[:120]}")
                _event(session, "snapshot", created=created)
            except (subprocess.SubprocessError, OSError) as exc:
                _event(session, "error", text=f"The snapshot failed ({exc}); nothing was changed. Please try again.")
                return

            session["messages"].append({"role": "user", "content": prompt})
            for _ in range(MAX_STEPS):
                if stop_event.is_set():
                    _event(session, "status", text="Stopped.")
                    break
                _event(session, "status", text="Claude is working…")
                try:
                    response = client.beta.messages.create(
                        model=MODEL,
                        max_tokens=16_000,
                        system=SYSTEM_PROMPT,
                        tools=TOOLS,
                        messages=session["messages"],
                        thinking={"type": "adaptive", "display": "summarized"},
                        extra_body={"output_config": {"effort": EFFORT}, "cache_control": {"type": "ephemeral"}},
                    )
                except anthropic.APIStatusError as exc:
                    _event(session, "error", text=f"Claude request failed ({exc.status_code}): {str(exc)[:300]}")
                    break
                except anthropic.APIConnectionError:
                    _event(session, "error", text="Claude could not be reached. Please try again.")
                    break
                cost = _cost(response.usage)
                session["cost"] = round(session.get("cost", 0.0) + cost, 4)
                session["messages"].append({"role": "assistant", "content": [_block_dict(block) for block in response.content]})
                for block in response.content:
                    if block.type == "thinking" and getattr(block, "thinking", ""):
                        _event(session, "thinking", text=block.thinking)
                    elif block.type == "text" and block.text.strip():
                        _event(session, "text", text=block.text)
                _event(session, "usage", cost=session["cost"])
                _save_session(session)

                if response.stop_reason == "refusal":
                    _event(session, "error", text="Claude declined this request.")
                    break
                if response.stop_reason in ("end_turn", "stop_sequence"):
                    break
                if response.stop_reason == "max_tokens":
                    session["messages"].append({"role": "user", "content": "Please continue."})
                    continue
                if response.stop_reason == "pause_turn":
                    continue

                results = []
                for block in response.content:
                    if block.type != "tool_use":
                        continue
                    params = dict(block.input or {})
                    if block.name == "bash":
                        if params.get("restart"):
                            shell.close()
                            output, is_error = "The shell was restarted.", False
                        else:
                            command = str(params.get("command", ""))
                            _event(session, "tool", tool="bash", detail=command)
                            output = shell.run(command, stop_event)
                            is_error = False
                    elif block.name == "str_replace_based_edit_tool":
                        _event(session, "tool", tool="edit", detail=f"{params.get('command')} {params.get('path')}")
                        try:
                            output = text_editor(params)
                            is_error = output.startswith("Error:")
                        except (OSError, ValueError) as exc:
                            output, is_error = f"Error: {exc}", True
                    else:
                        output, is_error = f"Unknown tool {block.name}", True
                    _event(session, "tool_result", text=output[-4_000:], error=is_error)
                    results.append({"type": "tool_result", "tool_use_id": block.id, "content": output or "(no output)", "is_error": is_error})
                session["messages"].append({"role": "user", "content": results})
                _save_session(session)
            else:
                _event(session, "error", text=f"Stopped after {MAX_STEPS} steps. Send a message to let Claude continue.")
    except Exception as exc:  # keep the session usable whatever happens
        _event(session, "error", text=f"The Builder hit an internal error: {exc}")
    finally:
        shell.close()
        session["running"] = False
        session["updated"] = time.time()
        _event(session, "done")
        _save_session(session)


class RunRequest(BaseModel):
    prompt: str = Field(min_length=1, max_length=20_000)
    session_id: Optional[str] = Field(default=None, max_length=32)


@router.post("/run")
def start_run(body: RunRequest, authorization: Optional[str] = Header(default=None)) -> dict:
    _require_owner(authorization)
    if not os.environ.get("ANTHROPIC_API_KEY"):
        raise HTTPException(status_code=503, detail="Claude is not configured on the backend (ANTHROPIC_API_KEY).")
    if _running_session_id():
        raise HTTPException(status_code=409, detail="The Builder is already working on a task.")
    if body.session_id:
        session = _load_session(body.session_id)
    else:
        session = {
            "id": uuid.uuid4().hex, "title": body.prompt.strip().splitlines()[0][:80], "created": time.time(),
            "updated": time.time(), "messages": [], "events": [], "cost": 0.0, "running": False,
        }
        with sessions_lock:
            sessions[session["id"]] = session
    _event(session, "user", text=body.prompt)
    session["running"] = True
    session["_stop"] = threading.Event()
    _save_session(session)
    threading.Thread(target=_run_agent, args=(session, body.prompt), daemon=True).start()
    return {"session_id": session["id"]}


@router.get("/sessions")
def get_sessions(authorization: Optional[str] = Header(default=None)) -> dict:
    _require_owner(authorization)
    found = []
    for path in sorted(SESSION_DIR.glob("*.json"), key=lambda item: item.stat().st_mtime, reverse=True)[:30]:
        try:
            data = json.loads(path.read_text())
        except (OSError, ValueError):
            continue
        found.append({"id": data["id"], "title": data.get("title", ""), "updated": data.get("updated", 0), "cost": data.get("cost", 0)})
    return {"sessions": found, "running": _running_session_id()}


@router.get("/sessions/{session_id}")
def get_session_events(session_id: str, after: int = -1, authorization: Optional[str] = Header(default=None)) -> dict:
    _require_owner(authorization)
    session = _load_session(session_id)
    events = [event for event in session["events"] if event["n"] > after]
    return {"id": session_id, "title": session.get("title", ""), "running": session.get("running", False), "cost": session.get("cost", 0), "events": events}


@router.post("/sessions/{session_id}/stop")
def stop_session(session_id: str, authorization: Optional[str] = Header(default=None)) -> dict:
    _require_owner(authorization)
    session = _load_session(session_id)
    stop = session.get("_stop")
    if stop:
        stop.set()
    return {"stopping": True}


@router.post("/restart-backend")
def restart_backend(authorization: Optional[str] = Header(default=None)) -> dict:
    """Restart the web backend shortly after answering, so backend code changes take effect."""
    _require_owner(authorization)
    if _running_session_id():
        raise HTTPException(status_code=409, detail="Please wait until the Builder has finished.")
    subprocess.Popen(
        ["bash", "-c", "sleep 2; systemctl --user restart mujocoweb-backend.service"],
        start_new_session=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    return {"restarting": True}
