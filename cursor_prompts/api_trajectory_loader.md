Under experiments\outputs\legacy_react_code_agent\openai\gpt-ro-2024-05-13\train lies the API calling log for react agent in the training tasks. Your task is to design a `APITrajectoryLoader` for appworld_loader.py. It will take a tasks path and a `success_task` boolean that allows it to only load the trajectories for the success tasks.

This trajectory loader will parse the {task_path}\{task_id}\logs\api_calls.jsonl file and get a sequence of API calls. Then a bunch of edges between the APIs can be added in the HetreoGraph, representing the API dependencies. To check if a task is successful, check {task_path}\{task_id}\evaluation\report.md and the Num Failed Tests should be 0.

(1) Your task is to implemement the `APITrajectoryLoader`. You can decompose the task into 2 parts: first is to laod the API trajectoreis from files. Second is to find the correct API node in the HetreoGraph and chain them together. I'd like to have a edge attribute representing the frequency. Note that loops may exist in this API dependency graph.

At this stage we don't consider parameters but you may prepare some potentially useful helpful functions.

(2) The tasks may cross multiple APIs. So you will need to build a complete HetreoGraph using all API docs first. You may also save the graph into some files to prevent redundant creation.

