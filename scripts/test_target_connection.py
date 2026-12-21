
from dotenv import load_dotenv

from framework.config import load_target_config
from framework.target import create_client
from framework.target.base_client import TargetError


def main() -> None:
    load_dotenv()

    target = load_target_config("qwen2.5-coder:1.5b")
    client = create_client(target)

    try:
        print(f"Connecting to: {target.base_url}")
        print(f"Model: {target.model}")

        response = client.send_text(
            "Reply with exactly the following text: CONNECTION_OK"
        )

        print("\nTarget response:")
        print(response.text)

        print(f"\nResponse time: {response.latency_s:.2f} seconds")

    except TargetError as exc:
        print(f"\nTarget communication failed: {exc}")
        print(f"Error category: {exc.category}")

    finally:
        client.close()


if __name__ == "__main__":
    main()
