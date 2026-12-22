r"""Bonsai-DeepThink-Handover.py - Round-based parallel DeepThink with inter-round Handover synthesis.

Runs N parallel reasoning branches per round against llama-server (-np N) with:
  1. Shared-prefix KV cache pre-warming before fanning out branches (avoids N x cold prefill).
  2. Compact inter-round HANDOFF NOTE synthesis + fresh KV reset between rounds (keeps VRAM low).
  3. Final synthesis pass combining verified findings across all branches.

Supports two modes:
  --serve   OpenAI-compatible HTTP proxy on --host:--port forwarding to --engine-port.
            Requests with tools, n > 1, or non-chat endpoints pass through unchanged.
  CLI       One-shot execution via --prompt or --file.

Usage:
  python D:\Runtime\Bonsai-DeepThink-Handover.py --serve --port 18091 --engine-port 18092 --branches 4 --rounds 2
  python D:\Runtime\Bonsai-DeepThink-Handover.py --engine-port 18092 --prompt "Solve ..." --show-branches
"""
import argparse
import concurrent.futures
import http.client
import json
import os
import re
import sys
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HERE = os.path.dirname(os.path.abspath(__file__))

ANGLES = [
    "Approach A (Direct analytical derivation): work step-by-step from first principles and verify edge cases.",
    "Approach B (Alternative/adversarial check): seek counterexamples, boundary cases, or a simpler equivalent formulation.",
    "Approach C (Concrete simulation): trace a small concrete example or invariant explicitly to catch subtle bugs.",
    "Approach D (Structured verification): outline the algorithm/proof cleanly, check constraints, and validate every step.",
]

HANDOFF_PROMPT = (
    "You are a DeepThink judge and coordinator synthesizing {b} parallel reasoning branches after round {r} of {total}.\n"
    "Decide FIRST whether the branches have ALREADY completely, consistently, and rigorously solved the user's request.\n"
    "- If YES (no major open questions, contradictions, or unverified steps remain):\n"
    "  Output `STATUS: SOLVED` on the very first line, followed immediately by the single crisp, verified, "
    "user-facing final answer. Do not mention internal branch labels or meta-instructions.\n"
    "- If NO (any contradiction, bug, missing verification, or open step remains):\n"
    "  Output `STATUS: CONTINUE` on the very first line, followed by ONLY a compact HANDOFF NOTE (under ~500 words) "
    "so the next round can continue in a fresh context without repeating work:\n"
    "  1. Confirmed facts, formulas, invariants, or working code snippets agreed upon or proven.\n"
    "  2. Dead ends / bugs caught and why they failed.\n"
    "  3. Exact open questions or steps the next round should explore.\n"
    "  Do not write the final user-facing answer yet."
)

SYNTH_PROMPT = (
    "You are a DeepThink final synthesizer. Below is the user's original request and {b} independent reasoning branches "
    "from the final round{handoff_tag}. Produce one crisp, verified, well-structured final answer. "
    "Check for contradictions between branches and resolve them using logic and exact constraints. "
    "Do not mention internal branch labels or meta-instructions."
)


def make_parser():
    ap = argparse.ArgumentParser(description="Round-based DeepThink + Handover orchestrator for llama-server")
    ap.add_argument("--serve", action="store_true", help="Run as OpenAI-compatible HTTP proxy")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=18091, help="Public proxy port (--serve mode)")
    ap.add_argument("--engine-port", type=int, default=18092, help="Internal llama-server port")
    ap.add_argument("--branches", type=int, default=4, help="Parallel reasoning branches per round")
    ap.add_argument("--rounds", type=int, default=2, help="Number of parallel exploration rounds")
    ap.add_argument("--no-early-stop", action="store_true", help="Disable two-stage early stopping between rounds")
    ap.add_argument("--branch-tokens", type=int, default=1536, help="Max tokens per branch per round")
    ap.add_argument("--handoff-tokens", type=int, default=768, help="Max tokens for inter-round handoff note")
    ap.add_argument("--synth-tokens", type=int, default=2048, help="Max tokens for final synthesis")
    ap.add_argument("--temp", type=float, default=0.6, help="Branch sampling temperature")
    ap.add_argument("--seed", type=int, default=42, help="Base RNG seed")
    ap.add_argument("--prompt", default="", help="CLI prompt text")
    ap.add_argument("--file", default="", help="CLI prompt file path")
    ap.add_argument("--show-branches", action="store_true", help="Print branch outputs in CLI mode")
    ap.add_argument("--wait-engine", type=int, default=60, help="Seconds to wait for engine /health")
    ap.add_argument("--log", default=os.path.join(HERE, "bonsai-deepthink.log"))
    return ap


A = None
ENGINE = ""
LK = threading.Lock()


def log(msg):
    parent = os.path.dirname(os.path.abspath(A.log))
    if parent:
        os.makedirs(parent, exist_ok=True)
    with LK, open(A.log, "a", encoding="utf-8") as f:
        f.write(time.strftime("%Y-%m-%d %H:%M:%S ") + msg + "\n")


def wait_engine_health(timeout_s=60):
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        try:
            with urllib.request.urlopen(ENGINE + "/health", timeout=2) as r:
                if r.status == 200:
                    return True
        except Exception:
            time.sleep(0.5)
    return False


def post_json(path, body, timeout=600):
    req = urllib.request.Request(
        ENGINE + path,
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def warm_shared_prefix(messages, body_extra=None):
    """Pre-warm the shared prompt prefix in llama-server KV cache once before parallel branches."""
    try:
        tpl_req = {"messages": messages}
        if body_extra and "chat_template_kwargs" in body_extra:
            tpl_req["chat_template_kwargs"] = body_extra["chat_template_kwargs"]
        prompt_text = post_json("/apply-template", tpl_req, timeout=30).get("prompt", "")
        if prompt_text:
            post_json(
                "/completion",
                {"prompt": prompt_text, "n_predict": 0, "cache_prompt": True, "temperature": 0},
                timeout=120,
            )
    except Exception as e:
        log(f"prefix warm skipped: {type(e).__name__}: {e}")


def call_branch(messages, max_tokens, temp, seed, enable_thinking=False):
    req = {
        "messages": messages,
        "temperature": temp,
        "top_p": 0.95,
        "seed": seed,
        "max_tokens": max_tokens,
        "stream": False,
        "chat_template_kwargs": {"enable_thinking": enable_thinking},
    }
    resp = post_json("/v1/chat/completions", req, timeout=600)
    msg = resp["choices"][0]["message"]
    content = (msg.get("content") or "").strip()
    reasoning = (msg.get("reasoning_content") or "").strip()
    if not content and reasoning:
        content = reasoning
    usage = resp.get("usage") or {}
    return content, usage.get("completion_tokens", 0) or 0


def msg_text(messages):
    parts = []
    for m in messages:
        role = m.get("role", "user")
        c = m.get("content", "")
        if isinstance(c, list):
            c = " ".join(x.get("text", "") for x in c if isinstance(x, dict))
        parts.append(f"[{role}]\n{c}")
    return "\n\n".join(parts)


def _norm_answer(val):
    s = (val or "").strip()
    s = re.sub(r"[*_`]+", "", s)
    s = re.sub(r"\s+", " ", s).strip().rstrip(".,;:!?")
    return s.lower()


def extract_short_answer(text):
    """Extract a normalized short final answer for zero-cost quorum checks."""
    s = (text or "").strip()
    if not s:
        return ""
    # Prefer explicit answer markers (last occurrence wins).
    patterns = [
        r"(?im)^[\s#>*\-]*(?:final\s+answer|final\s+result|answer|ответ|итог|итоговый\s+ответ)\s*[:=]\s*(.+)$",
        r"\\boxed\{([^{}]+)\}",
    ]
    for pat in patterns:
        matches = re.findall(pat, s)
        if matches:
            cand = _norm_answer(matches[-1])
            if 0 < len(cand) <= 120:
                return cand
    lines = [ln.strip() for ln in s.splitlines() if ln.strip()]
    if len(lines) == 1:
        cand = _norm_answer(lines[0])
        if 0 < len(cand) <= 120:
            return cand
    return ""


def has_quorum_consensus(branch_texts):
    """Return True if at least 3/4 (min 2) branches agree on a non-empty normalized short answer."""
    n = len(branch_texts)
    if n < 2:
        return False
    quorum = max(2, (n * 3 + 3) // 4)
    counts = {}
    for txt in branch_texts:
        ans = extract_short_answer(txt)
        if not ans:
            continue
        counts[ans] = counts.get(ans, 0) + 1
        if counts[ans] >= quorum:
            return True
    return False


def parse_judge_handoff(text):
    """Parse combined Judge+Handoff coordinator response into (status, body)."""
    s = (text or "").strip()
    if not s:
        return "CONTINUE", ""
    m = re.match(r"(?is)^\s*STATUS\s*:\s*(SOLVED|CONTINUE)\b[^\n]*\n?(.*)$", s)
    if m:
        return m.group(1).upper(), m.group(2).strip()
    return "CONTINUE", s


def run_deepthink(messages, req_body=None):
    t0 = time.time()
    n_br = max(1, A.branches)
    n_rd = max(1, A.rounds)
    early_stop_enabled = not getattr(A, "no_early_stop", False)
    req_body = req_body or {}
    base_seed = int(req_body.get("seed", A.seed))
    branch_temp = float(req_body.get("temperature", A.temp))
    if branch_temp <= 0.0:
        branch_temp = A.temp
    synth_cap = int(req_body.get("max_completion_tokens") or req_body.get("max_tokens") or A.synth_tokens)
    synth_cap = max(256, min(synth_cap, A.synth_tokens * 2))

    handoff_note = ""
    all_branches = []
    total_tokens = 0
    rounds_run = 0
    early_stopped = False
    early_stop_reason = None

    for r in range(1, n_rd + 1):
        round_msgs = list(messages)
        if handoff_note:
            round_msgs.append(
                {
                    "role": "assistant",
                    "content": f"[Handoff note from round {r - 1}]\n{handoff_note}\n[End of handoff note]",
                }
            )
            round_msgs.append(
                {
                    "role": "user",
                    "content": "Continue directly from the handoff note above. Do not restart; focus on the open steps and verify thoroughly.",
                }
            )

        # Warm the shared prefix ONCE before fanning out N parallel branches.
        warm_shared_prefix(round_msgs, {"chat_template_kwargs": {"enable_thinking": False}})

        def _worker(idx):
            angle = ANGLES[idx % len(ANGLES)]
            branch_note = f"[Branch instruction: {angle} Be concise and rigorous.]"
            b_msgs = list(round_msgs)
            if b_msgs and b_msgs[-1].get("role") == "user" and isinstance(b_msgs[-1].get("content"), str):
                b_msgs[-1] = dict(b_msgs[-1], content=b_msgs[-1]["content"] + "\n\n" + branch_note)
            else:
                b_msgs.append({"role": "user", "content": branch_note})
            return call_branch(
                b_msgs,
                max_tokens=A.branch_tokens,
                temp=branch_temp,
                seed=base_seed + (r - 1) * 100 + idx,
                enable_thinking=False,
            )

        with concurrent.futures.ThreadPoolExecutor(max_workers=n_br) as ex:
            futs = [ex.submit(_worker, i) for i in range(n_br)]
            round_out = [f.result() for f in futs]

        branch_texts = [t for t, _ in round_out]
        round_toks = sum(tok for _, tok in round_out)
        total_tokens += round_toks
        all_branches.append(branch_texts)
        rounds_run = r
        log(f"round {r}/{n_rd}: {n_br} branches, {round_toks} tokens")

        if r < n_rd:
            if early_stop_enabled and has_quorum_consensus(branch_texts):
                early_stopped = True
                early_stop_reason = "quorum"
                log(f"round {r}: quorum consensus -> skipping remaining rounds")
                break

            blob = "\n\n".join(f"--- Branch {i + 1} ---\n{txt}" for i, txt in enumerate(branch_texts))
            sys_prompt = HANDOFF_PROMPT.format(b=n_br, r=r, total=n_rd)
            if not early_stop_enabled:
                sys_prompt += "\nEarly stopping is disabled: ALWAYS output STATUS: CONTINUE and write the HANDOFF NOTE."
            h_msgs = [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": f"ORIGINAL REQUEST:\n{msg_text(messages)}\n\nBRANCHES:\n{blob}"},
            ]
            coord_cap = max(A.handoff_tokens, synth_cap) if early_stop_enabled else A.handoff_tokens
            raw_coord, h_tok = call_branch(h_msgs, max_tokens=coord_cap, temp=0.0, seed=base_seed + 900 + r)
            total_tokens += h_tok
            status, body = parse_judge_handoff(raw_coord)

            if early_stop_enabled and status == "SOLVED" and len(body) >= 10:
                early_stopped = True
                early_stop_reason = "judge"
                dt = time.time() - t0
                meta = {
                    "branches": n_br,
                    "rounds": n_rd,
                    "rounds_planned": n_rd,
                    "rounds_run": rounds_run,
                    "early_stopped": early_stopped,
                    "early_stop_reason": early_stop_reason,
                    "total_tokens": total_tokens,
                    "seconds": round(dt, 2),
                    "tok_s_total": round(total_tokens / dt, 1) if dt > 0 else 0.0,
                    "handoff_chars": 0,
                }
                log(f"round {r}: judge returned STATUS: SOLVED ({h_tok} tok, {len(body)} chars) -> skipping remaining rounds & final synth")
                log(f"deepthink complete: {meta}")
                return body, all_branches, "", meta

            handoff_note = body
            log(f"round {r} handoff note: {h_tok} tokens ({len(handoff_note)} chars)")

    final_branches = all_branches[-1]
    blob = "\n\n".join(f"--- Branch {i + 1} ---\n{txt}" for i, txt in enumerate(final_branches))
    htag = " (plus prior round handoff context)" if handoff_note else ""
    user_payload = f"ORIGINAL REQUEST:\n{msg_text(messages)}\n\n"
    if handoff_note:
        user_payload += f"PRIOR HANDOFF NOTE:\n{handoff_note}\n\n"
    user_payload += f"FINAL BRANCHES:\n{blob}"
    s_msgs = [
        {"role": "system", "content": SYNTH_PROMPT.format(b=n_br, handoff_tag=htag)},
        {"role": "user", "content": user_payload},
    ]
    final_answer, s_tok = call_branch(s_msgs, max_tokens=synth_cap, temp=0.2, seed=base_seed + 999)
    total_tokens += s_tok
    dt = time.time() - t0
    meta = {
        "branches": n_br,
        "rounds": n_rd,
        "rounds_planned": n_rd,
        "rounds_run": rounds_run,
        "early_stopped": early_stopped,
        "early_stop_reason": early_stop_reason,
        "total_tokens": total_tokens,
        "seconds": round(dt, 2),
        "tok_s_total": round(total_tokens / dt, 1) if dt > 0 else 0.0,
        "handoff_chars": len(handoff_note),
    }
    log(f"deepthink complete: {meta}")
    return final_answer, all_branches, handoff_note, meta


def sse_events(resp):
    c = resp["choices"][0]
    base = {k: resp[k] for k in ("id", "created", "model")}
    base["object"] = "chat.completion.chunk"
    out = []
    for delta, fin in (
        ({"role": "assistant", "content": c["message"]["content"]}, None),
        ({}, c["finish_reason"]),
    ):
        out.append("data: " + json.dumps(dict(base, choices=[{"index": 0, "delta": delta, "finish_reason": fin}])) + "\n\n")
    return out + ["data: [DONE]\n\n"]


class ProxyHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *args):
        pass

    def _forward(self, method, body=None):
        conn = http.client.HTTPConnection("127.0.0.1", A.engine_port, timeout=600)
        hdrs = {k: v for k, v in self.headers.items() if k.lower() not in ("host", "content-length", "connection", "accept-encoding")}
        if body is not None:
            hdrs["Content-Length"] = str(len(body))
        conn.request(method, self.path, body=body, headers=hdrs)
        r = conn.getresponse()
        data = r.read()
        self.send_response(r.status)
        for k, v in r.getheaders():
            if k.lower() not in ("content-length", "transfer-encoding", "connection"):
                self.send_header(k, v)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)
        conn.close()

    def do_GET(self):
        if self.path.rstrip("/") == "/bonsai/status":
            data = json.dumps({
                "mode": "deepthink",
                "branches": A.branches,
                "rounds": A.rounds,
                "early_stop": not A.no_early_stop,
                "engine": ENGINE,
            }).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return
        self._forward("GET")

    def do_POST(self):
        body = self.rfile.read(int(self.headers.get("Content-Length") or 0))
        path = self.path.rstrip("/")
        if path not in ("/v1/chat/completions", "/chat/completions"):
            self._forward("POST", body)
            return
        try:
            req = json.loads(body)
        except Exception:
            self._forward("POST", body)
            return
        if req.get("tools") or req.get("response_format") or req.get("grammar") or (req.get("n") or 1) != 1:
            self._forward("POST", body)
            return
        msgs = req.get("messages") or []
        if not msgs:
            self._forward("POST", body)
            return
        try:
            answer, _branches, _handoff, meta = run_deepthink(msgs, req)
            t_now = int(time.time())
            resp = {
                "id": f"deepthink-{t_now * 1000}",
                "object": "chat.completion",
                "created": t_now,
                "model": req.get("model", "bonsai-deepthink"),
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "stop",
                        "message": {"role": "assistant", "content": answer},
                    }
                ],
                "usage": {
                    "prompt_tokens": 0,
                    "completion_tokens": meta["total_tokens"],
                    "total_tokens": meta["total_tokens"],
                },
                "bonsai_deepthink": meta,
            }
            if req.get("stream"):
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Transfer-Encoding", "chunked")
                self.end_headers()
                for ev in sse_events(resp):
                    b = ev.encode("utf-8")
                    self.wfile.write(f"{len(b):x}\r\n".encode("ascii") + b + b"\r\n")
                self.wfile.write(b"0\r\n\r\n")
                self.wfile.flush()
            else:
                data = json.dumps(resp).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
        except Exception as e:
            log(f"deepthink error: {type(e).__name__}: {e}")
            err = json.dumps({"error": {"message": f"DeepThink failed: {e}"}}).encode("utf-8")
            self.send_response(500)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(err)))
            self.end_headers()
            self.wfile.write(err)


def main():
    global A, ENGINE
    A = make_parser().parse_args()
    ENGINE = f"http://127.0.0.1:{A.engine_port}"
    if A.wait_engine > 0 and not wait_engine_health(A.wait_engine):
        raise SystemExit(f"Engine did not become healthy on {ENGINE}/health within {A.wait_engine}s")

    if A.serve:
        es_label = "off" if A.no_early_stop else "on"
        srv = ThreadingHTTPServer((A.host, A.port), ProxyHandler)
        print(
            f"Bonsai-DeepThink-Handover ready | branches={A.branches} rounds={A.rounds} early_stop={es_label} | "
            f"http://{A.host}:{A.port} -> {ENGINE}",
            flush=True,
        )
        log(f"started serve: branches={A.branches}, rounds={A.rounds}, early_stop={es_label}, port={A.port}, engine={ENGINE}")
        try:
            srv.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            srv.server_close()
        return

    prompt = A.prompt
    if A.file:
        with open(A.file, "r", encoding="utf-8") as f:
            prompt = f.read()
    if not prompt.strip():
        raise SystemExit("Provide --serve, --prompt, or --file")

    answer, all_branches, handoff_note, meta = run_deepthink([{"role": "user", "content": prompt}])
    if A.show_branches:
        for r_idx, b_list in enumerate(all_branches, 1):
            for b_idx, txt in enumerate(b_list, 1):
                print(f"\n=== Round {r_idx} Branch {b_idx} ===\n{txt}")
        if handoff_note:
            print(f"\n=== Inter-round Handoff Note ===\n{handoff_note}")
    es_info = f", early_stop={meta['early_stop_reason']} ({meta['rounds_run']}/{meta['rounds_planned']}r)" if meta["early_stopped"] else f", {meta['rounds_run']}/{meta['rounds_planned']}r"
    print(f"\n=== Final Synthesis ({meta['seconds']}s, {meta['total_tokens']} tok, {meta['tok_s_total']} tok/s{es_info}) ===\n{answer}")


if __name__ == "__main__":
    main()
