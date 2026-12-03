# Contribution guide qcardia

Qcardia is an opensource package for quantitative cardiac imaging. We welcome contributions from the field of cardiac imaging to our package. Whether you find a bug, request a feature or make additions to the code, any contribution is valuable. This document outlines how you can best contribute.

## How to contribute
Before making a contribution, please read this entire document to make sure that your contribution is inline with our conventions and workflow.

### Make an issue
Before starting to make your changes, check if there already is an issue covering your topic. If this is note the case make an issue for your topic. This issue should contain the reason you want to make this change, supported by examples and/or literature. In the case of a bug also provide instructions on how to replicate it and the system and installation information for your environment. For inspiration, use the template:

> TODO: Make an issue template

### Fork the repository
Most contributes will not have write access to the main repository. If you want to contribute, make your own fork of the repository, by pressing the fork button on the main repository page of by using the command:

```powershell
gh repo fork q-cardIA/qcardia --clone
```

### Setup the environment
This guide assumes that `uv` is already installed, if that is not the case follow the instructions for installation [here](https://docs.astral.sh/uv/getting-started/installation/). After cloning your forked repository, checkout the branch that you will be working on. Give your branches a descriptive name. After checking out, run the following commands:

```terminal
uv sync
```
This creates the virtual environment with all dependencies installed. It also installs the packages itself in editable mode, so any changes you make are immediately in effect and can be tested.

### Make your changes
Always make your changes in a feature branch with a name which clearly shows what changes will be done on this branch.

#### Testing
We are in the process of rolling out test driven development for this project. So for any new changes please make sure that you write tests covering the majority of your code.

> TODO: Deal with slow and GPU tests

### Using linting etc.
> TODO: Write guide on linter settings.

### Document your change
Before making a PR, please verify that you have done sufficient inline documentation. 

> TODO: What would

### Log your change
> Question: Do we want a change log?

### Make a pull request
Once you have made your changes, push the branch to your own forked repository. Using the following commands:

```
git add .
git commit -m "You commit message"
git push origin <your feature branch name>
```

With this branch pushed to your forked repository, go to the main qcardia 
repository github page and open a pull requeest from your branch.

> Question: Do we want some kind of checklist 

## Contributing topics
> Areas where we especially would like contributions. For Zea that is for example the adding of example notebooks. 