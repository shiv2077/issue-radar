"""Issue radar: find fresh, unclaimed GitHub issues and push them to your phone.

Runs in GitHub Actions on a schedule. Uses only the Python standard library.

Environment variables:
  GITHUB_TOKEN    token for the GitHub API (Actions provides one)
  NTFY_TOPIC      ntfy.sh topic to push to (leave empty to only print)
  GEMINI_API_KEY  optional Google AI Studio key; if set, Gemini triages each hit
  GEMINI_MODEL    comma-separated Gemini models, tried in order until one answers
  RADAR_REPOS     comma-separated repos to watch
  RADAR_LOOKBACK_MIN  how far back each run looks, in minutes
"""

import json
import os
import re
import time
import urllib.parse
import urllib.request
from datetime import datetime, timedelta, timezone

REPOS = [r.strip() for r in os.environ.get("RADAR_REPOS", "vllm-project/vllm").split(",") if r.strip()]
LOOKBACK_MIN = int(os.environ.get("RADAR_LOOKBACK_MIN", "90"))
SEEN_FILE = os.environ.get("RADAR_SEEN_FILE", "seen.json")
TOKEN = os.environ.get("GITHUB_TOKEN", "")
NTFY_TOPIC = os.environ.get("NTFY_TOPIC", "")
GEMINI_KEY = os.environ.get("GEMINI_API_KEY", "")
GEMINI_MODELS = [m.strip() for m in os.environ.get("GEMINI_MODEL", "gemini-2.5-flash").split(",") if m.strip()]

# Titles that name hardware or setups a laptop with a 6 GB GPU can't test.
SKIP_TITLE = re.compile(
    r"\b(B200|GB200|GB10|H100|H200|H20|A100|MI\d{3}\w*|ROCm|AMD|XPU|Intel|NPU|Ascend|"
    r"TPU|Gaudi|HPU|multi-node|DGX|Blackwell|sm_?1[02]\d|TP\s*=\s*[2-9]|NVFP4|MXFP4|FP4)\b",
    re.I,
)
# Phrases that mean someone has already claimed the issue.
CLAIM = re.compile(
    r"(i'?d like to (work|take)|i'?ll take|i (can|will|want to) (take|work on|fix)|"
    r"working on (this|it|a fix)|assign (it|this) to me|preparing a fix|"
    r"opened (a )?pr|i'?ll open a pr|pr (is )?(up|opened)|fix is in #\d+)",
    re.I,
)

TRIAGE_PROMPT = """You screen GitHub issues for a contributor with a laptop: Linux, \
Python, Rust, one RTX 3060 GPU with 6 GB VRAM, no multi-GPU, no datacenter GPUs.
Answer in JSON only: {{"fit": true or false, "reason": "one short sentence"}}.
fit is true only if ALL hold: it is a real bug or small missing check with a clear cause; \
it can be reproduced and tested on CPU, with mocks, or on a 6 GB GPU; the fix looks small \
(one or a few files); nobody in the text has claimed it or linked a fix PR.

Title: {title}

Body (truncated):
{body}

Comments (truncated):
{comments}
"""


def http_json(url, data=None, headers=None):
    req = urllib.request.Request(url, data=data, headers=headers or {})
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.loads(r.read().decode())


def gh(path, params=None):
    url = "https://api.github.com" + path
    if params:
        url += "?" + urllib.parse.urlencode(params)
    headers = {"Accept": "application/vnd.github+json", "User-Agent": "issue-radar"}
    if TOKEN:
        headers["Authorization"] = f"Bearer {TOKEN}"
    try:
        return http_json(url, headers=headers)
    except urllib.error.HTTPError as e:
        msg = f"GitHub {e.code} on {path}: {e.read()[:300]!r}"
        raise (RateLimited if e.code in (403, 429) else RuntimeError)(msg) from None


class RateLimited(Exception):
    pass


def is_bug(item):
    labels = {lbl["name"].lower() for lbl in item.get("labels", [])}
    title = item["title"].lower()
    return "bug" in labels or "good first issue" in labels or title.startswith("[bug")


def claimed(repo, item):
    """Return (claimed, comment bodies). On a non-rate-limit API error, assume not claimed."""
    if item.get("comments", 0) == 0:
        return False, []
    time.sleep(1)  # Go easy on GitHub's secondary rate limit.
    try:
        comments = gh(f"/repos/{repo}/issues/{item['number']}/comments", {"per_page": 50})
    except RateLimited:
        raise
    except Exception as e:
        print(f"warning: comments for {repo}#{item['number']} not read: {e}")
        return False, ["(comments could not be read; check claims by hand)"]
    bodies = [c.get("body") or "" for c in comments]
    return any(CLAIM.search(b) for b in bodies), bodies


def gemini_triage(item, comments):
    """Return (fit, reason). Returns (True, reason) when Gemini is off or fails."""
    if not GEMINI_KEY:
        return True, "not triaged"
    prompt = TRIAGE_PROMPT.format(
        title=item["title"],
        body=(item.get("body") or "")[:6000],
        comments="\n---\n".join(comments)[:3000] or "(none)",
    )
    body = json.dumps({
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {"responseMimeType": "application/json", "temperature": 0},
    }).encode()
    err = "no model"
    for model in GEMINI_MODELS:  # Overloaded (5xx/429), slow or broken -> try the next one.
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
        try:
            out = http_json(url, data=body, headers={
                "Content-Type": "application/json", "x-goog-api-key": GEMINI_KEY})
            verdict = json.loads(out["candidates"][0]["content"]["parts"][0]["text"])
            return bool(verdict.get("fit")), str(verdict.get("reason", ""))[:200]
        except Exception as e:
            err = f"{type(e).__name__} {getattr(e, 'code', '')}".strip()
            print(f"warning: {model} failed on #{item['number']}: {err}")
    return True, f"triage failed: {err}"  # Never lose a hit because triage failed.


def notify(repo, item, reason):
    title = f"{repo.split('/')[1]} #{item['number']}"
    text = f"{item['title']}\n{reason}"
    print(f"HIT {title}: {item['title']} ({reason}) {item['html_url']}")
    if not NTFY_TOPIC:
        return
    req = urllib.request.Request(
        f"https://ntfy.sh/{NTFY_TOPIC}",
        data=text.encode(),
        headers={"Title": title, "Click": item["html_url"], "Tags": "mag"},
    )
    urllib.request.urlopen(req, timeout=30).close()


def main():
    try:
        with open(SEEN_FILE) as f:
            seen = set(json.load(f))
    except (OSError, ValueError):
        seen = set()
    since = (datetime.now(timezone.utc) - timedelta(minutes=LOOKBACK_MIN)).strftime("%Y-%m-%dT%H:%M:%SZ")
    repos = " ".join(f"repo:{r}" for r in REPOS)
    q = f"{repos} is:issue is:open no:assignee -linked:pr created:>={since}"
    try:
        items = gh("/search/issues", {"q": q, "sort": "created", "order": "desc", "per_page": 100})["items"]
        for item in items:
            repo = item["repository_url"].split("/repos/", 1)[1]
            key = f"{repo}#{item['number']}"
            if key in seen:
                continue
            if not is_bug(item) or SKIP_TITLE.search(item["title"]):
                seen.add(key)
                continue
            taken, comments = claimed(repo, item)  # May raise RateLimited; key stays unseen for next run.
            seen.add(key)
            if taken:
                continue
            fit, reason = gemini_triage(item, comments)
            if fit:
                notify(repo, item, reason)
    except RateLimited as e:
        print(f"warning: rate limited, stopping early; next run catches up. {e}")
    finally:
        # Save even after an error, so the next run doesn't send the same issues again.
        with open(SEEN_FILE, "w") as f:
            json.dump(sorted(seen)[-2000:], f)


if __name__ == "__main__":
    main()
