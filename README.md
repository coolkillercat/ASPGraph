# Graph

The Graph is stored as a `HetreoGraph` class. A API dependency graph is already built and is stored under `graph-builder/cache/complete_graph.pkl`.

# Build Graph From Scratch

## Install Appworld

If you want to build the graph by yourself, you need to install Appworld first. As requested by the Appworld, the data and experiments are not uploaded to this repository.

```
git lfs install  # needed anytime you use git as some files are tracked in Git LFS
pip install git+https://github.com/stonybrooknlp/appworld.git  # installs package in your site-packages directory
appworld install  # unpacks encrypted code in your site-packages directory
```

```
appworld download data
appworld download experiment-outputs
```

If you suffer from something like `TypeError`, try to reinstall `click==8.1.7`

## Build Graph
The script to build an API dependancy graph is `graph-builder/test_trajectory_loader.py`.