from brain.life import LifeRuntime


def main() -> None:
    runtime = LifeRuntime(use_local_model=False)

    while True:
        try:
            user = input("you> ").strip()
        except (EOFError, KeyboardInterrupt):
            runtime.save()
            print("\ncalibra> saved. bye")
            break

        while user.startswith("you>"):
            user = user.replace("you>", "", 1).strip()
        while user.startswith("calibra>"):
            user = user.replace("calibra>", "", 1).strip()

        if user.startswith("\\/"):
            user = "/" + user[2:]

        if not user:
            continue

        if user in {"/exit", "exit", "quit"}:
            runtime.save()
            print("calibra> saved. bye")
            break

        if user == "/status":
            print(runtime.status())
            continue

        if user.startswith("/remember "):
            runtime.remember(user.replace("/remember ", "", 1).strip())
            runtime.save()
            print("calibra> remembered")
            continue

        if user.startswith("/text "):
            payload = user.replace("/text ", "", 1)
            if " :: " not in payload:
                print("calibra> use: /text title :: source text")
                continue
            title, text = payload.split(" :: ", 1)
            result = runtime.ingest_text(title.strip(), text.strip())
            runtime.save()
            print("calibra>", result)
            continue

        if user.startswith("/file "):
            result = runtime.ingest_file(user.replace("/file ", "", 1).strip())
            runtime.save()
            print("calibra>", result)
            continue

        if user.startswith("/url "):
            result = runtime.ingest_url(user.replace("/url ", "", 1).strip())
            runtime.save()
            print("calibra>", result)
            continue

        if user.startswith("/ask "):
            response = runtime.ask(user.replace("/ask ", "", 1).strip())
            print(response.answer)
            continue

        if user.startswith("/context "):
            packet = runtime.context(user.replace("/context ", "", 1).strip())
            print(packet.to_prompt())
            continue

        if user.startswith("/synth "):
            result = runtime.synth(user.replace("/synth ", "", 1).strip())
            print(result.answer)
            continue

        if user == "/quality":
            report = runtime.quality()
            print("calibra>", report)
            continue

        if user.startswith("/teach "):
            result = runtime.teach(user.replace("/teach ", "", 1).strip())
            runtime.save()
            print("calibra>", result)
            continue

        if user.startswith("/auto "):
            report = runtime.auto(user.replace("/auto ", "", 1).strip())
            print("calibra>", report)
            continue

        print(
            "calibra> unknown command. Use /status, /remember, /text, /file, /url, /ask, /context, /synth, /quality, /teach, /auto, /exit."
        )


if __name__ == "__main__":
    main()
