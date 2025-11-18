from __future__ import annotations

import sys
from pathlib import Path
from pprint import pprint

CURRENT_DIR = Path(__file__).resolve().parent
current_dir_str = str(CURRENT_DIR)
if current_dir_str not in sys.path:
    sys.path.insert(0, current_dir_str)

from appworld import AppWorld
from static_analyser import annotate_edges


def main() -> None:
    wrapper_source = Path(__file__).with_name("API_wrapper.py").read_text(encoding="utf-8")
    wrapper_source_env = "\n".join(
        line for line in wrapper_source.splitlines() if not line.startswith("from __future__ import")
    ) + "\n"
    world = AppWorld(task_id="2a163ab_1")

    setup_code = wrapper_source_env + "recorder = Recorder()\napis = APIsWrapper(apis, recorder)\n"

    blocks = [
        ("Environment Interaction 1", "print(apis.api_docs.show_api_descriptions(app_name='venmo'))"),
        ("Environment Interaction 2", "print(apis.api_docs.show_api_doc(app_name='venmo', api_name='login'))"),
        ("Environment Interaction 3", "print(apis.api_docs.show_api_doc(app_name='supervisor', api_name='show_account_passwords'))"),
        (
            "Environment Interaction 4",
            """passwords = apis.supervisor.show_account_passwords()
venmo_password = next(item['password'] for item in passwords if item['account_name'] == 'venmo')
print(venmo_password)""",
        ),
        (
            "Environment Interaction 5",
            "venmo_login_result = apis.venmo.login(username='mel.bailey@gmail.com', password=venmo_password)\nprint(venmo_login_result)",
        ),
        ("Environment Interaction 6", "print(apis.api_docs.show_api_doc(app_name='venmo', api_name='show_social_feed'))"),
        (
            "Environment Interaction 7",
            """import datetime

access_token = venmo_login_result['access_token']
today = datetime.date.today().isoformat()
page_index = 0
transactions = []

while True:
    feed_page = apis.venmo.show_social_feed(access_token=access_token, page_index=page_index)
    if not feed_page:
        break
    transactions.extend(feed_page)
    page_index += 1

today_transactions = [txn for txn in transactions if txn['created_at'].startswith(today)]
print(today_transactions)""",
        ),
        ("Environment Interaction 8", "print(apis.api_docs.show_api_descriptions(app_name='phone'))"),
        ("Environment Interaction 9", "print(apis.api_docs.show_api_doc(app_name='phone', api_name='show_contact_relationships'))"),
        ("Environment Interaction 10", "relationships = apis.phone.show_contact_relationships()\nprint(relationships)"),
        ("Environment Interaction 11", "print(apis.api_docs.show_api_doc(app_name='phone', api_name='login'))"),
        (
            "Environment Interaction 12",
            """phone_password = next(item['password'] for item in passwords if item['account_name'] == 'phone')
print(phone_password)""",
        ),
        (
            "Environment Interaction 13",
            "phone_login_result = apis.phone.login(username='3383946795', password=phone_password)\nprint(phone_login_result)",
        ),
        (
            "Environment Interaction 14",
            """phone_access_token = phone_login_result['access_token']
relationships = apis.phone.show_contact_relationships(access_token=phone_access_token)
print(relationships)""",
        ),
        ("Environment Interaction 15", "print(apis.api_docs.show_api_doc(app_name='phone', api_name='search_contacts'))"),
        (
            "Environment Interaction 16",
            """roommates = []
page_index = 0

while True:
    contacts_page = apis.phone.search_contacts(access_token=phone_access_token, relationship='roommate', page_index=page_index)
    if not contacts_page:
        break
    roommates.extend(contacts_page)
    page_index += 1

print(roommates)""",
        ),
        (
            "Environment Interaction 17",
            """roommate_emails = {roommate['email'] for roommate in roommates}
roommate_transactions = [txn for txn in today_transactions if txn['sender']['email'] in roommate_emails or txn['receiver']['email'] in roommate_emails]
print(roommate_transactions)""",
        ),
        ("Environment Interaction 18", "print(apis.api_docs.show_api_doc(app_name='venmo', api_name='like_transaction'))"),
        (
            "Environment Interaction 19",
            """for txn in roommate_transactions:
    apis.venmo.like_transaction(transaction_id=txn['transaction_id'], access_token=access_token)""",
        ),
        ("Environment Interaction 20", "apis.supervisor.complete_task()"),
    ]

    try:
        setup_result = world.execute(setup_code)
        if setup_result.strip():
            print("--- Setup output ---")
            print(setup_result)

        if "recorder" not in world.shell.user_ns:
            print("Failed to install wrapper: 'recorder' missing in environment.")
            print(setup_result)
            world.close()
            return

        for name, code in blocks:
            # print(f"--- {name} ---")
            try:
                result = world.execute(code)
            except Exception as exc:
                print(f"Raised: {exc}")
            else:
                # print(result) 
                # no need the result to save terminal output token usage
                pass

        recorder = world.shell.user_ns.get("recorder")
        if recorder is None:
            print("Recorder not found in world.shell.user_ns")
            return

        cells = [code for _, code in blocks]
        annotate_edges(cells, recorder.edges)
        filled_edges = sum(1 for edge in recorder.edges if edge.get("bridge_snippets"))
        print(f"Annotated edges with snippets: {filled_edges}")
        invalid_call_ids = sum(
            1 for edge in recorder.edges if not isinstance(edge.get("dst", {}).get("call_id"), int)
        )
        print(f"Edges with non-int call_id: {invalid_call_ids}")
        print("Sample edges:")
        for edge in recorder.edges[:5]:
            pprint(edge)
            print(f"type bridge_var_names: {type(edge['bridge_var_names'])}")

        print(f"\nRecorder edges ({len(recorder.edges)} total):")
        edge_preview = recorder.edges[:]
        for edge in edge_preview:
            if edge["dst"]["api"] == "like_transaction":
                pprint(edge)
        remaining = len(recorder.edges) - len(edge_preview)
        if remaining > 0:
            print(f"... {remaining} additional edges not shown")

        iter_provenance = world.shell.user_ns.get("iter_provenance")
        if iter_provenance is None:
            namespace: dict[str, object] = {}
            exec(wrapper_source, namespace)
            iter_provenance = namespace["iter_provenance"]

        def summarize(name: str) -> None:
            value = world.shell.user_ns.get(name)
            if value is None:
                print(f"{name}: <missing>")
                return
            provs = {meta for meta in iter_provenance(value)}
            print(f"{name}: {type(value)} -> {provs}")

        print("\nProvenance summary:")
        for var_name in [
            "venmo_password",
            "venmo_login_result",
            "access_token",
            "today_transactions",
            "roommates",
            "roommate_transactions",
            "phone_password",
            "phone_login_result",
            "phone_access_token",
        ]:
            summarize(var_name)
    finally:
        world.close()

if __name__ == "__main__":
    main()

