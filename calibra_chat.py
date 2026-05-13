from brain.connectors import Calibra

brain = Calibra.local(
    vault_path="/tmp/calibra_chat_vault",
    use_local_model=True,
)

def graph_status():
    graph = brain.runtime.graph
    nodes = graph.all_nodes()
    edges = graph.all_edges()
    beliefs = [n for n in nodes if getattr(n, "node_type", "") == "belief"]
    evidence = [n for n in nodes if getattr(n, "node_type", "") == "evidence"]
    return (
        f"graph nodes={len(nodes)}, edges={len(edges)}, "
        f"beliefs={len(beliefs)}, evidence={len(evidence)}"
    )

print("Calibra SmolLM2 chat is ready.")
print("Commands:")
print("  /help")
print("  /status")
print("  /remember your text")
print("  /context your question")
print("  /exit\n")

while True:
    try:
        user = input("you> ").strip()
    except (EOFError, KeyboardInterrupt):
        print("\ncalibra> saved. bye")
        brain.save()
        break

    if not user:
        continue

    if user in {"/exit", "exit", "quit"}:
        brain.save()
        print("calibra> saved. bye")
        break

    if user == "/help":
        print("calibra> I can chat through SmolLM2, remember facts, show graph status, and show context packets.")
        print("calibra> Try: /remember Calibra uses SmolLM2 locally with graph memory.")
        print("calibra> Then: what does Calibra use locally?")
        continue

    if user == "/status" or "graph" in user.lower():
        print("calibra>", graph_status())
        continue

    if user.startswith("/remember "):
        text = user.replace("/remember ", "", 1).strip()
        if not text:
            print("calibra> give me text to remember")
            continue
        brain.remember(
            text,
            source_type="manual_chat",
            storage_mode="local_only",
        )
        brain.save()
        print("calibra> remembered")
        print("calibra>", graph_status())
        continue

    if user.startswith("/context "):
        question = user.replace("/context ", "", 1).strip()
        packet = brain.context(question)
        print(packet.to_prompt())
        continue

    if user.lower() in {"hi", "hello", "hey"}:
        print("calibra> hi — I am Calibra running with SmolLM2 and graph memory. Use /remember to teach me facts.")
        continue

    response = brain.ask(user)
    answer = getattr(response, "answer", str(response)).strip()

    # SmolLM2 sometimes echoes the whole prompt/context. Make the chat cleaner.
    if answer.startswith("CALIBRA CONTEXT PACKET"):
        print("calibra> I do not have enough stored graph memory to answer that yet. Use /remember to add facts.")
    else:
        print("calibra>", answer)
