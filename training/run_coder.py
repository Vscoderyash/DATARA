"""Run a trained DATARA text-and-code model from a terminal."""
import argparse

from training.inference import generate_text, load_model


def format_prompt(prompt):
    value = prompt.strip()
    if "Assistant:" in value:
        return value
    return f"User: {value}\nAssistant:"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["datara-coder-5m", "datara-coder-10m"], default="datara-coder-10m")
    parser.add_argument("--prompt", help="one prompt to complete; omit for an interactive terminal chat")
    parser.add_argument("--max-tokens", type=int, default=96)
    parser.add_argument("--temperature", type=float, default=0.7)
    args = parser.parse_args()
    load_model(args.model)
    if args.prompt is not None:
        print(generate_text(args.model, format_prompt(args.prompt), args.max_tokens, args.temperature))
        return
    print(f"DATARA {args.model} text-and-code model. Type /quit to leave.")
    while True:
        try:
            prompt = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return
        if prompt.casefold() in {"/quit", "/exit"}:
            return
        if prompt:
            print("DATARA: " + generate_text(args.model, format_prompt(prompt), args.max_tokens, args.temperature))


if __name__ == "__main__":
    main()
