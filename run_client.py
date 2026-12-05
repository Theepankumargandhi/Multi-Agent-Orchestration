import os

from client import AgentClient
from schema import ChatMessage

client = AgentClient()
user_id = os.getenv("USER_ID", "").strip()
password = os.getenv("USER_PASSWORD", "").strip()
if user_id and password:
    client.login(user_id=user_id, password=password)

print("Chat example:")
response = client.invoke("Tell me a brief joke?")
response.pretty_print()

print("\nStream example:")
for message in client.stream("Share a quick fun fact?"):
    if isinstance(message, str):
        print(message, flush=True, end="|")
    elif isinstance(message, ChatMessage):
        message.pretty_print()
    else:
        print(f"ERROR: Unknown type - {type(message)}")
