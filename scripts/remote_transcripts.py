"""Rebuild per-subagent transcripts, in the layout scripts/stage_a_audit.py reads, from saved pages of a session's
remote event log (the `list_events` tool of the claude-code-remote server, saved one page per file).

    python scripts/remote_transcripts.py <pages dir> <out dir>
    python scripts/stage_a_audit.py --transcripts <out dir> --prompts D/prompts --replies D/replies ...

Written 2026-12-07 by the thread that ran DR4's batch R300: its session (harness 2.1.337) had no Workflow tool and
ran its agent loop outside the container, so no subagent transcript reached local disk. The reviews were launched
through the Agent tool (the route of the calibration slow-cal-1) and audited from the event log. See
docs/release-day.md, "Launching the reviews".

Per subagent (agent id) it writes <out>/agent-<id>.jsonl with:
- the user messages the subagent was handed, in order (a message made only of text becomes a string, as in a
  local transcript); a text message other than the launch text of its Agent call is also written as an
  attachment of type queued_command, which the audit counts as a thread message copied into the context;
- every assistant event with the served model, content and usage as logged, plus the fields a local transcript
  carries per turn: requestId, requestedModel (the model the harness resolved the launch's model to, from the
  Agent call's result), effort (from the Agent call's input: what was asked; the log has no per-turn effort),
  attributionAgent (the logged subagent_type) and version "remote-event-log".
It also writes <out>/launches.json: per agent id the Agent call's arguments (without the prompt), the resolved
model, status, events seen by kind and the hand-back request's cache-creation tokens (an estimate of the
review's output: the logged usage is the count at the start of each response).
"""
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    pages, out = Path(argv[0]), Path(argv[1])
    out.mkdir(parents=True, exist_ok=True)
    seen, events = set(), []
    for p in sorted(pages.glob('page-*.json')):
        s = p.read_text()
        raw = json.loads(s)
        if isinstance(raw, list):
            raw = json.loads(raw[0]['text'])
        for e in raw['ccr']['data']:
            h = hashlib.sha256(json.dumps(e, sort_keys=True).encode()).hexdigest()
            if h in seen:
                continue
            seen.add(h)
            events.append(e)
    events.sort(key=lambda e: e['created_at'])

    launch_by_tool = {}          # Agent tool_use id -> input
    agent_tool = {}              # agent id -> Agent tool_use id
    result_by_agent = {}
    per_agent = defaultdict(list)
    kinds = defaultdict(Counter)
    for e in events:
        k = [x for x in e if x != 'created_at'][0]
        v = e[k]
        c = v.get('internal_anthropic_catchall', v) if isinstance(v, dict) else {}
        m = c.get('message') or {}
        aid = c.get('agent_id')
        if k == 'assistant' and c.get('parent_tool_use_id') is None:
            for b in m.get('content') or []:
                if b.get('type') == 'tool_use' and b.get('name') == 'Agent':
                    launch_by_tool[b['id']] = b.get('input') or {}
        if k == 'system' and c.get('subtype') == 'task_started':
            agent_tool[c['task_id']] = c.get('tool_use_id')
        tur = c.get('tool_use_result')
        if isinstance(tur, dict) and tur.get('agentId'):
            result_by_agent[tur['agentId']] = tur
        if aid:
            kinds[aid][k] += 1
            per_agent[aid].append((e['created_at'], k, c))

    launches = {}
    for aid, evs in per_agent.items():
        inp = launch_by_tool.get(agent_tool.get(aid), {})
        res = result_by_agent.get(aid, {})
        task = inp.get('prompt')
        lines, last_cc, ctx = [], None, {}
        for ts, k, c in evs:
            m = c.get('message') or {}
            if k == 'user':
                cont = m.get('content')
                if isinstance(cont, list) and cont and all(b.get('type') == 'text' for b in cont):
                    text = ''.join(b.get('text', '') for b in cont)
                    if text != task:
                        lines.append({'type': 'attachment', 'timestamp': c.get('timestamp'),
                                      'attachment': {'type': 'queued_command', 'first_words': text[:60]}})
                    cont = text
                lines.append({'type': 'user', 'timestamp': c.get('timestamp'), 'message': {'role': 'user', 'content': cont}})
            elif k == 'assistant':
                usage = m.get('usage') or {}
                last_cc = usage.get('cache_creation_input_tokens')
                ctx[c.get('request_id')] = sum(int(usage.get(x) or 0) for x in
                                               ('input_tokens', 'cache_creation_input_tokens', 'cache_read_input_tokens'))
                lines.append({'type': 'assistant', 'timestamp': c.get('timestamp'), 'message': m,
                              'requestId': c.get('request_id'), 'requestedModel': res.get('resolvedModel'),
                              'effort': inp.get('effort'), 'attributionAgent': c.get('subagent_type'),
                              'version': 'remote-event-log', 'isApiErrorMessage': c.get('isApiErrorMessage')})
        (out / f'agent-{aid}.jsonl').write_text(''.join(json.dumps(x) + '\n' for x in lines))
        launches[aid] = {'launch': {x: inp.get(x) for x in inp if x != 'prompt'}, 'resolved_model': res.get('resolvedModel'),
                         'status': res.get('status'), 'events': dict(kinds[aid]), 'handback_cache_creation': last_cc,
                         'context_per_request': list(ctx.values()),
                         'output_estimate': (list(ctx.values())[-1] - list(ctx.values())[-2]) if len(ctx) >= 2 else None}
    (out / 'launches.json').write_text(json.dumps(launches, indent=1))
    print(f'{len(events)} events, {len(per_agent)} subagents')
    return 0


if __name__ == "__main__":
    sys.exit(main())
