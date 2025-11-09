Build a Hetreo Graph with 3 kind of node types based on the API docs in APPworld. The docs are under data/api_docs/standard. 

The API node will have some parameters and states as API dependencies linked into them, and they will link to some result state nodes and response parameters. You will also need to convert the response JSON into parameter nodes if the status is success.

Your task is to (1) build a hetreo graph class. (2) load the json API docs and convert them into discrete graphs(At this stage you don't need to care about cross API relations).

The 3 types of node examples: 

**API node**:
"app_name": "amazon",
"api_name": "signup",
"path": "/amazon/account",
"method": "POST",
"description": "Sign up to create account."

**Parameter node** 
(from input)
"name": "first_name",
"type": "string",
"required": true,
"description": "Your first name",
"default": null,
"constraints": [
    "length >= 1"
]

# from response, you will see something like:
"first_name": "string"

Convert them into the same format:
"name": "first_name",
"type": "string",
"required": true,
"description": "", -> leave blank
"default": null, -> leave blank
"constraints": [ -> leave blank
]

**State node**
description
is_success_status

===
(1) Don't merge parameters or states by their names or descriptions. (2) make the data types most compatible, only use 2 types: boolean and text. (3) Your design is not compatible to other node types, think about building a more compatible framework that the node attributes may vary. And build a specific node type and graph loader for our APPworld api docs. (3) after you finished the actions above, visualize the graph.