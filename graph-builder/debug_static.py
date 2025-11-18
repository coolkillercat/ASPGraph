import ast
from API_wrapper import ProvMeta
import static_analyser as sa

print("module path:", sa.__file__)

cells = [
    """passwords = apis.supervisor.show_account_passwords()
venmo_password = next(item['password'] for item in passwords if item['account_name'] == 'venmo')
venmo_login_result = apis.venmo.login(username='mel.bailey@gmail.com', password=venmo_password)
"""
]

edge = {
    "src_meta": ProvMeta(
        app="supervisor",
        api="show_account_passwords",
        call_id=3,
        path=("success", "*", "password"),
    ),
    "dst": {"app": "venmo", "api": "login", "param": "password", "call_id": 4},
    "bridge_var_names": set(),
    "bridge_snippets": [],
}

parsed = [ast.parse(cell, mode="exec") for cell in cells]
call_sites = sa._collect_call_sites(parsed)
for site in call_sites:
    print("call site:", site)
grouped_index = {}
for site in call_sites:
    grouped_index.setdefault((site.app, site.api), []).append(site)
# Manual call site selection is internal to module; skipping external call.

sa.annotate_edges(cells, [edge])
print(edge)

