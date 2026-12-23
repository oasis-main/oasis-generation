# Partial backend config for the infrastructure broker (see main.tf, "WHO APPLIES").
# The path below is a read-write bind of the host folder
# ~/Library/Application Support/oasis-x/tfstate, outside every repository and
# every other container's mounts.
path = "/reach/tfstate/oasis-generation/dev.tfstate"
