from pathlib import Path

from brain.connectors import Calibra
from brain.memory_quality import run_memory_quality_report
from brain.product_api import build_runtime_status
from brain.research import fetch_url, ingest_research_source, ingest_url_text
from brain.storage import MemoryPolicy

VAULT = "/tmp/calibra_power_vault"

brain = Calibra.local(
    vault_path=VAULT,
    use_local_model=True,
)

policy = MemoryPolicy(storage_mode="local_only")


def graph_status():
    graph = brain.runtime.graph
    nodes = graph.all_nodes()
    edges = graph.all_edges()
    beliefs = [n for n in nodes if getattr(n, "node_type", "") == "belief"]
    evidence = [n for n in nodes if getattr(n, "node_type", "") == "evidence"]
    return {
        "nodes": len(nodes),
        "edges": len(edges),
        "beliefs": len(beliefs),
        "evidence": len(evidence),
    }


def print_status():
    status = build_runtime_status(graph=brain.runtime.graph)
    print("calibra> status:", graph_status())
    print("calibra> model:", status["model_summary"]["active_model_id"])
    print("calibra> tools:", status["skill_summary"])


def remember(text: str):
    brain.remember(
        text,
        source_type="manual_note",
        storage_mode="local_only",
    )
    brain.save()
    print("calibra> remembered")
    print("calibra>", graph_status())


def ingest_text(title: str, text: str):
    result = ingest_url_text(
        f"manual:{title}",
        text,
        brain.runtime.graph,
        source_type="manual_text",
        title=title,
        policy=policy,
    )
    brain.save()
    print("calibra> ingested:", result)
    print("calibra>", graph_status())


def ingest_file(path: str):
    p = Path(path).expanduser()
    if not p.exists():
        print("calibra> file not found:", p)
        return
    text = p.read_text(errors="ignore")
    ingest_text(p.name, text)


def ingest_url(url: str):
    print("calibra> fetching read-only source:", url)
    source = fetch_url(url)
    result = ingest_research_source(
        source,
        brain.runtime.graph,
        policy=policy,
    )
    brain.save()
    print("calibra> ingested:", result)
    print("calibra>", graph_status())


def clean_answer(answer: str) -> str:
    lines = []
    seen_repeats = {}

    for line in answer.splitlines():
        clean = line.strip()
        if not clean:
            if lines and lines[-1] != "":
                lines.append("")
            continue

        key = clean.lower()
        seen_repeats[key] = seen_repeats.get(key, 0) + 1

        if seen_repeats[key] > 2:
            break

        if clean.lower().startswith("i have not disclosed any other information"):
            break

        lines.append(clean)

    cleaned = "\n".join(lines).strip()
    if len(cleaned) > 1200:
        cleaned = cleaned[:1200].rstrip() + "..."
    return cleaned


def ask(question: str):
    packet = brain.context(question)
    print("\n--- CONTEXT USED ---")
    print(packet.to_prompt())
    print("--- END CONTEXT ---\n")

    response = brain.ask(question)
    answer = getattr(response, "answer", str(response)).strip()
    answer = clean_answer(answer)

    if answer.startswith("CALIBRA CONTEXT PACKET"):
        print("calibra> I need more graph memory to answer cleanly. Use /remember, /text, /file, or /url.")
    else:
        print("calibra>", answer)


def facts_from_packet(packet):
    text = packet.to_prompt()
    facts = []
    in_facts = False

    for raw in text.splitlines():
        line = raw.strip()

        if line.startswith("Relevant facts:"):
            in_facts = True
            continue

        if line.startswith("Rationale:") or line.startswith("Instructions:"):
            break

        if not in_facts:
            continue

        if line == "- none":
            continue

        if ". " in line and line[0].isdigit():
            fact = line.split(". ", 1)[1]
        else:
            fact = line

        if " (node_id=" in fact:
            fact = fact.split(" (node_id=", 1)[0]

        fact = fact.strip()
        if fact and fact not in facts:
            facts.append(fact)

    return facts


def synthesize(question: str):
    packet = brain.context(question)
    facts = facts_from_packet(packet)
    q = question.lower()

    print("\n--- CONTEXT USED ---")
    print(packet.to_prompt())
    print("--- END CONTEXT ---\n")

    if not facts:
        print("calibra> I do not have enough graph memory to answer yet. Add knowledge with /remember, /text, /file, or /url.")
        return

    print("calibra> Based on graph memory:")
    for i, fact in enumerate(facts[:6], start=1):
        print(f"  {i}. {fact}")

    print("\ncalibra> Short answer:")

    if "govern" in q or "policy" in q or "approval" in q:
        print("  Governed automation is important because it tracks actions, approvals, evidence, failures, retries, and policy decisions before allowing external side effects.")
        return

    if "small local model" in q or "local model" in q or "smollm" in q:
        print("  Calibra makes small local models more useful by pairing them with graph memory, high-quality context, retrieval, validation, and evidence-linked facts.")
        return

    if "realtime" in q or "real-time" in q:
        print("  Realtime AI agents need low-latency inference, fast context retrieval, reliable tool control, and policy gates to operate safely.")
        return

    if "why" in q:
        if len(facts) >= 2:
            print(f"  Because {facts[0][0].lower() + facts[0][1:]} Also, {facts[1][0].lower() + facts[1][1:]}")
        else:
            print("  Because " + facts[0][0].lower() + facts[0][1:])
        return

    if "what" in q or "how" in q:
        print("  " + facts[0])
        return

    print("  The strongest graph facts are: " + " ".join(facts[:3]))


def quality():
    report = run_memory_quality_report(brain.runtime.graph)
    print("calibra> duplicate_groups:", report.duplicate_groups)
    print("calibra> weak_node_ids:", report.weak_node_ids)
    print("calibra> recommended_actions:")
    for action in report.recommended_actions:
        print(" -", action)


def teach_topic(topic: str):
    lessons = {
        "small local model automation": [
            "Small local models become more capable when paired with graph memory, retrieval, validation, and high-quality context.",
            "Automation should improve memory and context quality without mutating model weights.",
            "A safe local AI runtime should track sources, evidence, actions, failures, retries, and approval requirements.",
            "Graph memory improves retrieval by connecting facts through entities, evidence, source documents, and relationships.",
            "Immune filtering helps prevent weak, unsafe, or prompt-injected claims from entering memory.",
        ],
        "realtime ai agents": [
            "Realtime AI agents need low-latency inference, streaming input, fast context retrieval, and reliable tool control.",
            "Realtime APIs are useful for voice agents, live assistants, and interactive audio applications.",
            "Agent runtime systems should track actions, evidence, failures, retries, and approval requirements.",
            "Policy gates and recovery loops help realtime agents avoid unsafe autonomous behavior.",
        ],
    }

    key = topic.strip().lower()
    facts = lessons.get(key)
    if not facts:
        print("calibra> no built-in lesson for that topic yet")
        print("calibra> available:", ", ".join(sorted(lessons.keys())))
        return

    for index, fact in enumerate(facts, start=1):
        ingest_text(f"lesson-{key}-{index}", fact)

    print("calibra> taught topic:", topic)
    print("calibra>", graph_status())


def auto_cycle(goal: str):
    print("calibra> running safe automation cycle")
    print("calibra> goal:", goal)

    print("\n[1] status")
    print_status()

    print("\n[2] context + synthesized answer")
    synthesize(goal)

    print("\n[3] memory quality")
    quality()

    print("\ncalibra> automation cycle complete. No weights changed. No unsafe action executed.")


print("Calibra Automation Runner is ready.")
print("SmolLM2 + graph memory + immune/quality filters + safe automation.")
print("")
print("Commands:")
print("  /status")
print("  /remember <fact>")
print("  /text <title> :: <source text>")
print("  /file <path>")
print("  /url <url>          # user-triggered read-only fetch")
print("  /ask <question>")
print("  /context <question>")
print("  /synth <question>")
print("  /quality")
print("  /teach <topic>")
print("  /auto <goal>")
print("  /exit")
print("")

while True:
    try:
        user = input("you> ").strip()

        while user.startswith("you>"):
            user = user.replace("you>", "", 1).strip()
        while user.startswith("calibra>"):
            user = user.replace("calibra>", "", 1).strip()
        if user.startswith("\\/"):
            user = "/" + user[2:]

    except (EOFError, KeyboardInterrupt):
        brain.save()
        print("\ncalibra> saved. bye")
        break

    if not user:
        continue

    if user in {"/exit", "exit", "quit"}:
        brain.save()
        print("calibra> saved. bye")
        break

    if user == "/status":
        print_status()
        continue

    if user.startswith("/remember "):
        remember(user.replace("/remember ", "", 1).strip())
        continue

    if user.startswith("/text "):
        payload = user.replace("/text ", "", 1)
        if " :: " not in payload:
            print("calibra> use: /text title :: source text")
            continue
        title, text = payload.split(" :: ", 1)
        ingest_text(title.strip(), text.strip())
        continue

    if user.startswith("/file "):
        ingest_file(user.replace("/file ", "", 1).strip())
        continue

    if user.startswith("/url "):
        ingest_url(user.replace("/url ", "", 1).strip())
        continue

    if user.startswith("/ask "):
        ask(user.replace("/ask ", "", 1).strip())
        continue

    if user.startswith("/context "):
        question = user.replace("/context ", "", 1).strip()
        print(brain.context(question).to_prompt())
        continue

    if user.startswith("/synth "):
        synthesize(user.replace("/synth ", "", 1).strip())
        continue

    if user == "/quality":
        quality()
        continue

    if user.startswith("/teach "):
        teach_topic(user.replace("/teach ", "", 1).strip())
        continue

    if user.startswith("/auto "):
        auto_cycle(user.replace("/auto ", "", 1).strip())
        continue

    print("calibra> unknown command. Use /status, /remember, /text, /file, /url, /ask, /context, /synth, /quality, /teach, /auto, /exit.")
